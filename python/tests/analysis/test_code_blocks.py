"""Shape checks and grouping for code-block membership."""

import pytest

from bloqade.lanes.analysis.code_blocks import (
    CodeBlock,
    CodeBlockTag,
    block_shape_error,
    group_code_blocks,
)
from bloqade.lanes.bytecode.encoding import LocationAddress as L


def test_block_shape_accepts_contiguous_position_ordered_run():
    assert block_shape_error([L(2, 3), L(2, 4), L(2, 5)], sites_per_word=8) is None


@pytest.mark.parametrize(
    "locations, sites_per_word, fragment",
    [
        ([], 8, "empty"),
        ([L(0, s) for s in range(9)], 8, "a word has only 8 sites"),
        ([L(0, 0), L(2, 1)], 8, "spans several words"),
        ([L(0, 0), L(0, 2)], 8, "got sites [0, 2]"),
        ([L(0, 1), L(0, 0)], 8, "got sites [1, 0]"),
    ],
)
def test_block_shape_reports_each_violation(locations, sites_per_word, fragment):
    reason = block_shape_error(locations, sites_per_word)
    assert reason is not None and fragment in reason


def test_block_shape_skips_size_check_without_word_size():
    assert block_shape_error([L(0, s) for s in range(9)]) is None


def test_group_code_blocks_orders_by_block_and_position():
    tags = {
        5: CodeBlockTag(1, 1),
        2: CodeBlockTag(0, 0),
        4: CodeBlockTag(1, 0),
        3: CodeBlockTag(0, 1),
    }
    assert group_code_blocks(tags) == (CodeBlock(0, (2, 3)), CodeBlock(1, (4, 5)))


def test_group_code_blocks_rejects_missing_positions():
    with pytest.raises(ValueError, match="non-contiguous positions"):
        group_code_blocks({0: CodeBlockTag(0, 0), 1: CodeBlockTag(0, 2)})
