# Qubits on Rails: Multi-Agent Routing for Neutral-Atom Quantum Processors

This file holds the final abstract for a talk based on the `bloqade-lanes`
package, followed by a brief for an agent that will help build the slides.

## Abstract

In a neutral-atom quantum computer, the qubits are individual atoms held in a grid of optical traps. A two-qubit gate can only be applied to two atoms that sit next to each other. Compiling a circuit therefore involves a transport problem in addition to gate scheduling. Atoms must be moved repeatedly so that each pair of qubits the circuit entangles is brought together before its gate. The device that moves the atoms is an acousto-optic deflector (AOD), and its geometry determines which moves are possible. An AOD draws a set of horizontal and vertical lines across the plane of the processor. Each intersection of a horizontal and a vertical line forms an optical trap, which can hold an atom and carry it along as the lines move. The lines can slide, but they can never cross, merge, or split. A single AOD move therefore shifts a whole rectangle of atoms at once. Atoms in the same row move together vertically, atoms in the same column move together horizontally, and the rows and columns never change order.

On top of this primitive, we define a graph embedded in the processor plane whose nodes are trap locations and whose edges, called lanes, are the possible transport paths for atoms. The lanes are grouped into buses. A bus is a set of lanes whose sources and destinations both satisfy the AOD constraint, so the lanes of a bus can be used in the same move. This turns a continuous control problem into a discrete one, which we reformulate as a multi-agent pathfinding (MAPF) problem with a twist. Agents do not move individually. Each step selects one bus and one rectangle of atoms that move together, so a shape constraint on the move itself is added to the usual collision rules. We examine which standard MAPF techniques carry over to this setting and which do not. A final extension concerns the use of two AODs. With two AODs, the forward and backward moves along a lane can be executed at the same time, which exchanges the atoms at its two ends. Lane routing then becomes a token swapping problem on the lane graph, where the rectangle constraint determines which swaps are available.

---

## Brief for the slide-building agent

You are helping the speaker turn the abstract above into slides. The abstract
is final and was agreed sentence by sentence, so treat it as the source of
truth for the talk's claims, terminology, and tone. This brief records the
context behind it: who the talk is for, the outline the speaker gave, and the
wording decisions the speaker made explicitly. Follow those decisions on the
slides and in any speaker notes, because the speaker has already rejected the
alternatives.

The talk length, slide count, venue, and slide format have not been decided.
Ask the speaker for these before producing a full deck.

### Audience and goal

The audience is computer scientists at graduate level. They know a little
quantum computing (what a qubit and a gate are, roughly) and nothing about
neutral-atom physics. The goal is to give them enough of a reference frame to
start working on routing for a fixed-lane architecture. The routing problem is
the centre of the talk. The hardware material exists to motivate the
constraints, and should take no more time than that requires.

The audience is described here so you can pitch the material correctly. The
content itself should not talk about the audience (see the wording rules
below).

### Outline

The speaker's outline has four parts, in this order.

1. **Introduction to neutral atoms.** What a qubit is in this platform, how
   gates work, and how atoms are shuttled with an AOD, including the AOD's
   geometric constraints.
2. **Lane-based movement architecture.** What a lane is and what a bus is.
3. **The routing problem.** Stated as a multi-agent routing problem that is
   more restrictive than the standard one because of the AOD constraint.
4. **Extension to two AODs.** Executing the forward and backward moves with
   two AODs turns routing into a token swapping problem. The only solution
   approach covered in any detail is the Beneš network version.

### How each idea is explained

These are the explanations the speaker settled on. Reuse them, ideally as
figures, since most of them were chosen because they are easy to picture.

- **Qubits and gates.** Qubits are individual atoms held in a grid of optical
  traps. A two-qubit gate can only be applied to two atoms that sit next to
  each other. Compilation therefore contains a transport problem in addition
  to gate scheduling.
- **The AOD.** An AOD draws a set of horizontal and vertical lines across the
  plane of the processor. Each intersection of a horizontal and a vertical
  line is an optical trap that can hold an atom and carry it as the lines
  move. The lines can slide, but they can never cross, merge, or split.
- **The AOD constraint.** One AOD move shifts a whole rectangle of atoms at
  once. Atoms in the same row move together vertically, atoms in the same
  column move together horizontally, and rows and columns never change order.
  The formal statement is that the move is separable and order-preserving. The
  abstract uses the row and column description instead of those terms; the
  slides may introduce the formal terms after the picture, not before it.
- **Lanes.** Define a graph embedded in the processor plane. Its nodes are
  trap locations. Its edges are called lanes, and they are the possible
  transport paths for atoms. Define lanes this way before the word is used for
  anything else.
- **Buses.** Lanes are grouped into buses. A bus is a set of lanes whose
  sources and destinations both satisfy the AOD constraint, so the lanes of a
  bus can be used in the same move.
- **The routing problem.** Fixed lanes turn a continuous control problem into
  a discrete one, which is reformulated as multi-agent pathfinding (MAPF) with
  a twist: agents do not move individually. Each step selects one bus and one
  rectangle of atoms that move together. A shape constraint on the move itself
  is added to the usual collision rules.
- **Two AODs.** With two AODs, the forward and backward moves along a lane can
  be executed at the same time, which exchanges the atoms at its two ends.
  Lane routing then becomes a token swapping problem on the lane graph, and
  the rectangle constraint determines which swaps are available. The speaker
  wants this part kept short, with the Beneš network version as the one
  approach that gets explained. The speaker has not yet said how that version
  works, so ask for the explanation instead of reconstructing it.

### Wording rules the speaker set

- **Do not name the device.** Leave out "Gemini" and other
  hardware-generation details. They are not important for this talk.
- **Do not address or describe the audience in the content.** Write about the
  subject, not about who is listening.
- **Use "we", never "I".** For example, "which we reformulate as a multi-agent
  pathfinding problem". Where a statement is about the talk's structure, make
  it impersonal ("A final extension concerns the use of two AODs").
- **Keep sentences short.** Where a comma is extending a sentence into a
  second thought, split it into two sentences.
- **No em-dash asides.** Write the aside as its own full clause or sentence.
- **Use plain wording.** The speaker flagged "crux" as an example of
  stylised, machine-sounding phrasing to avoid. Prefer the ordinary word.
- **Avoid hardware jargon, or replace it with a picture.** The speaker
  rejected "tones" because the audience does not know what they physically
  are. Describe what a component does in the processor plane (lines,
  intersections, rectangles) and leave out how it is implemented.
- **Say "a graph embedded in the processor plane", not "planar graph".** A
  computer science audience reads "planar" as "drawable with no edge
  crossings", and that property was not established for the lane graph.
- **Do not promise results.** The abstract says the talk examines which MAPF
  techniques carry over and which do not. It claims no benchmark numbers or
  solver comparisons. Add such claims only if the speaker supplies them.

### Scope decisions

- **Zones and words are not in the abstract.** The repository's architecture
  model organises traps into zones and words, with buses at three scopes
  (site, word, and zone buses). The speaker's graph definition replaced the
  sentence that mentioned zones. Introduce these concepts on a slide only if
  that slide needs them, and ask the speaker first.
- **The two-AOD material is not implemented in this repository.** The speaker
  confirmed this. The work lives in a separate repository that was not
  available when this brief was written, so nothing here about it has been
  checked against code. The description of the mechanism (simultaneous forward
  and backward moves exchanging the atoms at a lane's ends) comes from the
  speaker's outline.
- **Keep the two-AOD part brief.** The speaker does not want to go into detail
  on the token swapping work, with one exception: the Beneš network version.
  Do not survey other token swapping algorithms or results. Get the content
  for the Beneš network slides from the speaker.

### Where to look in this repository

- `docs/src/arch/zone-centric-concepts.md` is a visual guide to zones, words,
  the three bus types, and the rectangle constraint, with ASCII diagrams that
  can seed figures.
- `docs/src/arch/archspec.md`, section "Bus Well-Formedness", gives the
  precise rule that a bus must be one AOD operation: sources form a complete
  grid, and the move is separable and order-preserving. The same file
  describes lane addresses, including the forward and backward direction of a
  lane, which is relevant to the two-AOD part.
- `docs/src/arch/interactive-visualization.md` and
  `python/bloqade/lanes/visualize/` cover the package's visualisation tools.
  They were not reviewed when this brief was written, but they are the likely
  source for real architecture and move figures.
- `AGENT.md` at the repository root describes the compilation pipeline
  (circuit, placement, moves) and the search and benchmark infrastructure, for
  background on how the package solves the routing problem today.
