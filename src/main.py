import logging

import hydra

from src.pipeline_logging.setup_logging import setup_bootstrap_logging, setup_pipeline_logging
from src.pipeline.context.run_context import RunContext
from src.pipeline.experiment.experiment_pipeline import ExperimentPipeline
from src.pipeline.pipeline import IPipeline
from src.pipeline.run_context_factory import RunContextFactory
from src.pipeline.stage_factory import StageFactory
from src.pipeline.benchmark.benchmark_pipeline import BenchmarkPipeline
from src.pipeline.training.training_pipeline import TrainingPipeline
from src.types.dto.config.experiment_config import Mode
from src.types.dto.config.protocol_config import RigorLevel
from src.validation.config_validator import ExperimentConfigValidator
from src.validation.methodology.methodology_report import resolve_report_dir
from src.validation.methodology.methodology_validator import MethodologyValidator
from src.validation.methodology.rule_loader import RulesCatalogError
from src.validation.methodology.rule_validator import RuleValidator
from src.validation.methodology.runtime_methodology_guard import MethodologyViolationError, RuntimeMethodologyGuard

# A logger for this file
log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def my_app(cfg):
    setup_bootstrap_logging()

    log.info("Experiment start")

    validator = ExperimentConfigValidator()
    validation_res = validator.validate(cfg)
    if validation_res.is_valid:
        log.info("Config successfully validated")
    else:
        log.error("Validation failed")
        return

    ex_conf = validation_res.config

    # Methodology validation (rules: configs/methodology/, strictness: protocol.rigor; rigor=none skips it)
    if ex_conf.protocol.rigor == RigorLevel.NONE:
        log.warning("Methodology validation disabled (protocol.rigor=none): rules are not applied")
        methodology_guard = RuntimeMethodologyGuard.disabled(ex_conf)
    else:
        try:
            rule_catalog = RuleValidator().validate()
        except RulesCatalogError as error:
            log.error("Invalid methodology rules configuration: %s", error)
            return

        methodology_validator = MethodologyValidator(rule_catalog)
        methodology_report = methodology_validator.validate(ex_conf)
        report_path = methodology_report.save(resolve_report_dir(ex_conf))
        if methodology_report.is_valid:
            log.info(f"Methodology validated (rigor={methodology_report.rigor.value}, violations={len(methodology_report.violations)}), report: {report_path}")
        else:
            log.error(f"Methodology validation failed (rigor={methodology_report.rigor.value}), report: {report_path}")
            return
        methodology_guard = RuntimeMethodologyGuard(methodology_validator, ex_conf)

    # Logging setup
    setup_pipeline_logging(ex_conf.logging)

    sf = StageFactory(ex_conf)

    dl = sf.create_data_loader()
    raw_preprocessing = sf.create_raw_preprocessing_stage()
    paradigm = sf.create_paradigm_stage()
    epoch_preprocessing = sf.create_epoch_preprocessing_stage()
    visualizer = sf.create_visualizer()
    saver = sf.create_saver()
    model_serializer = sf.create_model_serializer()

    run_ctx_factory: RunContextFactory = RunContextFactory()
    run_ctx: RunContext = run_ctx_factory.create(ex_conf, "pepa zetek", "adam mika")

    pipeline: IPipeline

    if ex_conf.mode == Mode.TRAINING.value:
        raw_augmentation = sf.create_raw_augmentation_stage()
        split = sf.create_split_stage()
        augmentation = sf.create_augmentation_stage()
        dataset_exporter = sf.create_dataset_exporter_stage()
        final_trainer = sf.create_final_trainer_stage()
        evaluator = sf.create_single_model_evaluator_stage()

        pipeline = TrainingPipeline(
            dl,
            raw_preprocessing,
            raw_augmentation,
            paradigm,
            epoch_preprocessing,
            split,
            augmentation,
            dataset_exporter,
            final_trainer,
            evaluator,
            visualizer,
            saver,
            model_serializer,
            methodology_guard,
        )

    elif ex_conf.mode == Mode.EXPERIMENT.value:
        model_loader = sf.create_model_loader()
        evaluator = sf.create_inference_evaluator_stage()

        pipeline = ExperimentPipeline(
            data_loader=dl,
            raw_preprocessing=raw_preprocessing,
            paradigm=paradigm,
            epoch_preprocessing=epoch_preprocessing,
            model_loader=model_loader,
            evaluator=evaluator,
            visualizer=visualizer,
            artifact_saver=saver,
            model_serializer=model_serializer,
            methodology_guard=methodology_guard,
        )
    elif ex_conf.mode == Mode.BENCHMARK.value:
        raw_augmentation = sf.create_raw_augmentation_stage()
        split = sf.create_split_stage()
        augmentation = sf.create_augmentation_stage()
        dataset_exporter = sf.create_dataset_exporter_stage()
        model_trainer = sf.create_model_trainer_stage()
        evaluator = sf.create_fold_evaluator_stage()

        pipeline = BenchmarkPipeline(
            data_loader=dl,
            raw_preprocessing=raw_preprocessing,
            raw_augmentation=raw_augmentation,
            paradigm=paradigm,
            epoch_preprocessing=epoch_preprocessing,
            splitting=split,
            augmentation=augmentation,
            dataset_exporter=dataset_exporter,
            model_trainer=model_trainer,
            evaluator=evaluator,
            visualizer=visualizer,
            methodology_guard=methodology_guard,
        )
    else:
        raise ValueError(f"Mode {ex_conf.mode} is not supported")

    try:
        pipeline.run(ex_conf, run_ctx)
    except MethodologyViolationError as error:
        log.error("%s", error)


if __name__ == "__main__":
    my_app()
