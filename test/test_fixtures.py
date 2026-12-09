"""Smoke test of the synthetic fixtures."""


def test_dataset_fixture(dataset: tuple) -> None:
    """Shapes match the competition data and the special graphs are in place."""
    train, labels, test = dataset
    assert (len(train), len(labels), len(test)) == (60, 60, 20)
    assert train[0].num_edges == 0
    assert train[1].edge_attr.shape == (12, 3)
    assert train[2].edge_index.equal(train[1].edge_index) and labels[2] == labels[1]
