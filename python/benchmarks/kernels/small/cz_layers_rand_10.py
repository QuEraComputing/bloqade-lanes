"""Wide random CZ-layer benchmark kernel."""

from kirin.dialects import ilist

from bloqade import squin


@squin.kernel(typeinfer=True, fold=True)
def cz_layers_rand_10():
    """10 qubits, six layers of five disjoint CZ pairs (seeded random, frozen).

    Every layer pairs all ten qubits, so the choice of which qubit of each pair
    moves decides how many pairs can share a bus. The bundled logical kernels
    have at most two pairs per layer, too few for that choice to matter.
    """
    q = squin.qalloc(10)
    squin.broadcast.cz(
        ilist.IList([q[2], q[3], q[1], q[0], q[8]]),
        ilist.IList([q[7], q[6], q[5], q[4], q[9]]),
    )
    squin.broadcast.cz(
        ilist.IList([q[4], q[9], q[6], q[5], q[7]]),
        ilist.IList([q[3], q[8], q[1], q[2], q[0]]),
    )
    squin.broadcast.cz(
        ilist.IList([q[4], q[6], q[7], q[2], q[8]]),
        ilist.IList([q[1], q[5], q[0], q[3], q[9]]),
    )
    squin.broadcast.cz(
        ilist.IList([q[5], q[7], q[0], q[8], q[3]]),
        ilist.IList([q[6], q[4], q[9], q[1], q[2]]),
    )
    squin.broadcast.cz(
        ilist.IList([q[5], q[7], q[9], q[4], q[2]]),
        ilist.IList([q[6], q[1], q[8], q[3], q[0]]),
    )
    squin.broadcast.cz(
        ilist.IList([q[1], q[4], q[5], q[8], q[7]]),
        ilist.IList([q[0], q[9], q[6], q[3], q[2]]),
    )
