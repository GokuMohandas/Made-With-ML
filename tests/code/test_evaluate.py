import numpy as np

from madewithml import evaluate


def test_per_class_metrics_use_label_ids_instead_of_mapping_order():
    metrics = evaluate.get_per_class_metrics(
        y_true=np.array([0, 0, 1]),
        y_pred=np.array([0, 0, 0]),
        class_to_index={"vision": 1, "language": 0},
    )

    assert list(metrics) == ["language", "vision"]
    assert metrics["language"]["num_samples"] == 2
    assert metrics["language"]["recall"] == 1
    assert metrics["vision"]["num_samples"] == 1
    assert metrics["vision"]["precision"] == 0


def test_per_class_metrics_include_classes_missing_from_the_split():
    metrics = evaluate.get_per_class_metrics(
        y_true=np.array([0, 2]),
        y_pred=np.array([0, 2]),
        class_to_index={"language": 0, "vision": 1, "other": 2},
    )

    assert metrics["vision"] == {"precision": 0, "recall": 0, "f1": 0, "num_samples": 0}
    assert metrics["other"]["f1"] == 1
