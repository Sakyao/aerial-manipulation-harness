---
name: acquire-and-place
description: >-
  Acquire an object and move it to a destination. Supply target and destination
  as visual descriptions. Set detach true if the instruction requests
  separating the object from a support to which it is attached.
---

# Acquire and place

Locate, grasp, optionally detach, locate the destination, and place.
The tool order is declared in workflow.yaml. If object or destination localization
returns no usable geometry and search is enabled, look from untried wrist
viewpoints, then localize the same target again in the current episode. Keep
the current jaw command during each view change.
