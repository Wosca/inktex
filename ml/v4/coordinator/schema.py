"""Shared page-graph schema. Every data source maps onto these classes; -1 means "this source does not label it"."""
CLASSES = ("prose", "math", "math_label", "drawing", "connector", "container", "mark", "scratch")
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
UNLABELLED = -1

# Per-stroke int32 columns stored for each page.
#   cls      class id
#   group    smallest unit sent downstream: one equation, one text line, one drawing, one arrow
#   block    parent text block / list / table / marking (reading unit)
#   parent   enclosing diagram, used for `labels_object`; -1 if none
STROKE_COLUMNS = ("cls", "group", "block", "parent")
