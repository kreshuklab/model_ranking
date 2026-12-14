from typing import Annotated
import typer

from pytorch3dunet.unet3d.config import (
    load_config_direct,  # pyright: ignore[reportUnknownVariableType]
)
#from pytorch3dunet.predict import (
#    predict,  
#)

from model_ranking.consistency import (
    run_consistency_evaluation,
)
from model_ranking.data_structures import (
    #EvaluateConfig,
    ConsistencyConfig,
    ForegroundFilterConfig,
    SummaryResultsConfig,
)
#from model_ranking.evaluation import run_performance_evaluation
from model_ranking.results import (
    run_foreground_patch_selection,
    save_summary_metrics,
)


def main(
    config: Annotated[str, typer.Option(help="Path to the config file", exists=True)],
):

    cfg, _ = load_config_direct(config)
    #predict(cfg)
    #eval_config = EvaluateConfig.model_validate(cfg["evaluation"])
    #_ = run_performance_evaluation(eval_config)
    #    
    consis_config = ConsistencyConfig.model_validate(cfg["consistency"])
    _, _ = run_consistency_evaluation(consis_config)
    # save summary metrics
    summary_config = SummaryResultsConfig.model_validate(cfg["summary_results"])
    if isinstance(summary_config.filter_patches, ForegroundFilterConfig):
        _ = run_foreground_patch_selection(summary_config)
    save_summary_metrics(summary_config)


if __name__ == "__main__":
    typer.run(main)
