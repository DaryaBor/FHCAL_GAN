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


def get_front_face_z_cm():
    """Optional verified FHCal front-face Z (cm) for track extrapolation."""
    value = os.environ.get('FHCAL_FRONT_Z_CM')
    return None if value is None or value.strip() == '' else float(value)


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


def form_dataset(train: bool = False) -> torch.utils.data.Dataset:
    data_filename = os.environ.get('FHCAL_DATA_FILENAME', DEFAULT_DATA_FILENAME)
    data_filepath = os.path.join(global_config.paths.data_dir_path, data_filename)

    assert os.path.exists(data_filepath), (
        f'Dataset not found: {data_filepath}'
    )

    # Report-19 geometry/map; combined datasets must use the same configuration.
    geometry, module_map = data.fhcal_geometry_report_19()
    dataset = data.get_physics_dataset(
        data_filepath, geometry=geometry,
        module_map=module_map,
        train=train,
        front_z=get_front_face_z_cm(),
    )
    return data.UnifiedDatasetWrapper(dataset)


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

    train_dataset = form_dataset(train=True)
    val_dataset = form_dataset(train=False)

    # Use the entire held-out 10% for validation (no further subsampling).
    print(f'Train events: {len(train_dataset)}; validation events: {len(val_dataset)}')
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
    model_name = f'physics_flow_fraction_virtual25_{architecture}_allnodes_entrypoint'
    data_filename = os.environ.get('FHCAL_DATA_FILENAME', DEFAULT_DATA_FILENAME)
    if data_filename != DEFAULT_DATA_FILENAME:
        model_name += '_' + os.path.splitext(os.path.basename(data_filename))[0]
    model_name = os.environ.get('FHCAL_MODEL_NAME', model_name)
    print(f'Model: {model_name}; dataset: {data_filename}; graph: {graph}; architecture: {architecture}; condition: FHCal entry XYZ + momentum + PDG')
    print(f'Front-face Z fallback (cm): {os.environ.get("FHCAL_FRONT_Z_CM", "not set; NPZ entry point required")}')
    gan_trainer, epoch_trainer = form_gan_trainer(model_name=model_name, n_epochs=15, architecture=architecture)
    gan = None
    for epoch, gan in gan_trainer:
        pass
    # evaluate model somehow ...
    return gan


if __name__ == '__main__':
    run()


