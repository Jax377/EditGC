# What counts as a change in geometry

An edit changes geometry when it moves, bends, adds or removes an outline.
Adding or duplicating an object also changes the set of outlines. Replacing
an object while preserving its outline can change its appearance without
changing that outline.

A shift, tilt or zoom of the entire picture counts as a change. We retain
the movement observed when an editor is asked to return an image unchanged.
We correct only for [known preprocessing crops](../editor_alignment.md)
that determine which part of the input reaches the editor.
