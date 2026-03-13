from __future__ import annotations
from pathlib import Path
from typing import Optional
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory


def _build_triples_factory(kg_dir: Path):

    train = kg_dir / "train.txt"
    valid = kg_dir / "valid.txt"
    test = kg_dir / "test.txt"

    if not train.exists():
        return None

    training = TriplesFactory.from_path(train)
    validation = TriplesFactory.from_path(valid) if valid.exists() else None
    testing = TriplesFactory.from_path(test) if test.exists() else None

    return training, validation, testing


def train_embedding(
    kg_dir: str = "data/YAGO3-10",
    dimension: int = 100,
    epochs: int = 5,
    learning_rate: float = 4e-4,
):

    kg_path = Path(kg_dir)
    triples = _build_triples_factory(kg_path)

    kwargs = dict(
        model="ComplEx",
        model_kwargs=dict(embedding_dim=dimension),
        training_kwargs=dict(num_epochs=epochs),
        optimizer_kwargs=dict(lr=learning_rate),
        evaluator="RankBasedEvaluator",
    )

    if triples is not None:

        training, validation, testing = triples

        result = pipeline(
            training=training,
            validation=validation,
            testing=testing,
            **kwargs,
        )

    else:
        result = pipeline(dataset="YAGO3-10", **kwargs)

    print(result.metric_results.to_dict())
    result.save_to_directory("pretrained/complex_yago3")
    return result

if __name__ == "__main__":
    print("Starting KG training...")
    result = train_embedding()

    print("Training finished!")

    # print evaluation metrics
    try:
        print("Metrics:")
        print(result.metric_results.to_dict())
    except Exception:
        print("No evaluation metrics available.")


    