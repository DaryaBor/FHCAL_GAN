"""
This file is expecting the 'pipeline' package name to be defined
This file completely defines the experiment to run
"""
import os
from random import random
from typing import Tuple, Generator, Optional, Dict, List

import numpy as np
import torch
import torch.utils.data

from pipeline import data
from pipeline.sampling import DEFAULT_MIN_TRAIN_EVENTS, DEFAULT_SAMPLE_SEED
from pipeline import logger
from pipeline.discriminators import CaloganPhysicsDiscriminator3D
from pipeline.evaluation import evaluate_model
from pipeline.experiment_setup import experiments_storage, global_config, init_logger
from pipeline.gan import GAN
from pipeline.generators import FlowFractionGenerator
from pipeline.device import get_local_device
from pipeline.metrics import *
from pipeline.config import load_global_config
from pipeline.custom_metrics import *
from pipeline.predicates import TrainPredicate, IgnoreFirstNEpochsPredicate, EachNthEpochPredicate
from pipeline.regularizer import *
from pipeline.results_storage import ResultsStorage
from pipeline.storage import ExperimentsStorage, ModelParts
from pipeline.train import Stepper, WganEpochTrainer, GanTrainer


DEFAULT_DATA_FILENAME = 'fhcal_data_muons_81619.npz'


def form_metric() -> Metric:
    return MetricsSequence(
        # BetaMetric(),
        # DiscriminatorParameterMetric('r'),
        CriticValuesDistributionMetric(values_cnt=1000),
        # Grid-based PhysicsDataStatistics expects [B,L,7,9].
        # Keep the existing critic metric for physical-module tensors.
    )


def form_metric_predicate() -> Optional[TrainPredicate]:
    return IgnoreFirstNEpochsPredicate(0) & EachNthEpochPredicate(5)
    # return None


def form_result_metrics() -> Metric:
    return MetricsSequence(
                DataStatistics(
                    KLDivergence(LongitudualClusterAsymmetryMetric()),
                    KLDivergence(TransverseClusterAsymmetryMetric()),
                    KLDivergence(ClusterLongitudualWidthMetric()),
                    KLDivergence(ClusterTransverseWidthMetric()),
                ),
            )


def sampling_options():
    return dict(
        min_train_events=int(os.environ.get('FHCAL_MIN_TRAIN_EVENTS', DEFAULT_MIN_TRAIN_EVENTS)),
        events_per_group=int(os.environ['FHCAL_EVENTS_PER_GROUP'])
            if os.environ.get('FHCAL_EVENTS_PER_GROUP') else None,
        seed=int(os.environ.get('FHCAL_SAMPLE_SEED', DEFAULT_SAMPLE_SEED)),
    )


def form_datasets():
    data_filename = os.environ.get('FHCAL_DATA_FILENAME', DEFAULT_DATA_FILENAME)
    data_filepath = os.path.join(global_config.paths.data_dir_path, data_filename)

    assert os.path.exists(data_filepath), (
        f'Dataset not found: {data_filepath}'
    )

    # Report-19 geometry/map; combined datasets must use the same configuration.
    geometry, module_map = data.fhcal_geometry_report_19()
    train, val, plan = data.get_balanced_physics_datasets(
        data_filepath, geometry=geometry, module_map=module_map, **sampling_options()
    )
    print(f'Balanced sampling: seed={plan.seed}, groups={len(plan.groups)}, '
          f'reference groups={plan.reference_groups}')
    print(f'Train events: {len(train):,}; validation events: {len(val):,}')
    print('Group (module, p, theta, phi, DX, DY): train / validation')
    for key, n_train, n_val in zip(plan.groups, plan.train_counts, plan.val_counts):
        print(f'  {tuple(key)}: {n_train:,} / {n_val:,}')
    return data.UnifiedDatasetWrapper(train), data.UnifiedDatasetWrapper(val)


def form_dataset(train: bool = False) -> torch.utils.data.Dataset:
    train_dataset, val_dataset = form_datasets()
    return train_dataset if train else val_dataset


def form_gan_trainer(
    model_name: str,
    gan_model: Optional[GAN] = None,
    n_epochs: int = 100,
    *,
    architecture: str = CaloganPhysicsDiscriminator3D.DEFAULT_ARCHITECTURE,
) -> Generator[Tuple[int, GAN], None, GAN]:
    """
    :return: a generator that yields (epoch number, gan_model after this epoch)
    """
    logger_cm_fn = init_logger(model_name)
    metric = form_metric()
    metric_predicate = form_metric_predicate()

    train_dataset, val_dataset = form_datasets()
    noise_dimension = 64

    def normal_noise_generator(n: int) -> torch.Tensor:
        return torch.randn(n, noise_dimension)

    geometry, _ = data.fhcal_geometry_report_19()
    condition_dim = train_dataset.dataset.condition_dim
    generator = FlowFractionGenerator(
        geometry, condition_dim, noise_dim=noise_dimension,
        condition_state=train_dataset.dataset.condition_state,
        dilation_rates=(1, 2, 4),
    )
    discriminator = CaloganPhysicsDiscriminator3D(geometry, condition_dim, architecture=architecture)
    # discriminator = apply_normalization(discriminator, MultiplyOutputNormalizer, coef=2., is_trainable_coef=False)
    # discriminator = apply_normalization(discriminator, WeakSpectralNormalizer, beta=2., is_trainable_beta=False)
    # discriminator = apply_normalization(discriminator, ABCASNormalizer)

    # regularizer = BasicRegularizer(lambda: sum(p.norm(2) for p in discriminator.parameters()))
    # regularizer = PowRegularizer(regularizer, 2)
    # regularizer = MultiplierRegularizer(regularizer, start_value=1.)
    regularizer = None
    # lambd = 1.
    # normalization_loss = lambda: lambd*discriminator.coef**2

    model_dir = experiments_storage.get_model_dir(model_name)
    if gan_model is None:
        if not os.path.isfile(model_dir.get_part_filepath(ModelParts.TRAINING_CHECKPOINT)):
            print('Fitting conditional energy flow on the training split')
            training_data = train_dataset.dataset
            train_total = training_data.energy.sum(dim=(1, 2))
            generator.energy_flow.to(get_local_device()).fit(train_total, training_data.conditions)
        gan_model = GAN(generator, discriminator, normal_noise_generator)
    else:
        generator, discriminator = gan_model.generator, gan_model.discriminator


    generator_stepper = Stepper(
      optimizer=torch.optim.Adam(
          (parameter for parameter in generator.parameters() if parameter.requires_grad),
          lr=1e-4, betas=(0.0, 0.9)
      )
    )


    discriminator_stepper = Stepper(
        optimizer=torch.optim.Adam(
            discriminator.parameters(),
            lr=1e-4, betas=(0.0, 0.9)
        )
    )

    epoch_trainer = WganEpochTrainer(
        n_critic=5,
        batch_size=100,
        physical_modules=True,
        lambda_gp=10.0,
        lambda_energy=0.0,
        lambda_sparsity=0.0,
        lambda_layer_fraction=0.5,
        lambda_quantile=0.0,
        condition_on_total_energy=True,
        lambda_peak=0.1,
        lambda_layer_distribution=0.5
    )

    trainer = GanTrainer(model_dir=model_dir, use_saved_checkpoint=True, save_checkpoint_once_in_epoch=5)
    train_gan_generator = trainer.train(gan_model=gan_model,
                                        train_dataset=train_dataset, val_dataset=val_dataset,
                                        generator_stepper=generator_stepper,
                                        critic_stepper=discriminator_stepper,
                                        epoch_trainer=epoch_trainer,
                                        n_epochs=n_epochs,
                                        metric=metric, metric_predicate=metric_predicate,
                                        logger_cm_fn=logger_cm_fn,
                                        regularizer=regularizer)
    return train_gan_generator, epoch_trainer


def run() -> GAN:
    graph = CaloganPhysicsDiscriminator3D.GRAPH_TYPE
    if os.environ.get('FHCAL_GNN_GRAPH', graph) != graph:
        raise ValueError(f'Only FHCAL_GNN_GRAPH={graph} is supported.')
    architecture = os.environ.get('FHCAL_ARCHITECTURE', CaloganPhysicsDiscriminator3D.DEFAULT_ARCHITECTURE)
    if architecture not in CaloganPhysicsDiscriminator3D.ARCHITECTURES:
        choices = ', '.join(CaloganPhysicsDiscriminator3D.ARCHITECTURES)
        raise ValueError(f'Invalid FHCAL_ARCHITECTURE {architecture!r}; use {choices}.')
    model_name = f'physics_flow_fraction_virtual25_{architecture}_allnodes_impact'
    data_filename = os.environ.get('FHCAL_DATA_FILENAME', DEFAULT_DATA_FILENAME)
    if data_filename != DEFAULT_DATA_FILENAME:
        model_name += '_' + os.path.splitext(os.path.basename(data_filename))[0]
    options = sampling_options()
    quota = options['events_per_group']
    model_name += f"_balanced{options['min_train_events']}_seed{options['seed']}"
    if quota is not None:
        model_name += f'_group{quota}'
    model_name = os.environ.get('FHCAL_MODEL_NAME', model_name)
    print(f'Model: {model_name}; dataset: {data_filename}; graph: {graph}; architecture: {architecture}; condition: nominal FHCal impact + initial momentum + PDG')
    gan_trainer, epoch_trainer = form_gan_trainer(model_name=model_name, n_epochs=15, architecture=architecture)
    gan = None
    for epoch, gan in gan_trainer:
        pass
    # evaluate model somehow ...
    return gan


if __name__ == '__main__':
    run()


