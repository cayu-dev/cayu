"""The knowledge upkeep preset (``cayu.knowledge.upkeep``) in a generated project.

A project with the `knowledge` capability calls it where its app is built and puts its
prompt part, written out, in the agent's prompt. One without the capability gets neither.
"""

from __future__ import annotations

REGISTRATION_IMPORT = "from knowledge.maintenance import register_knowledge_checks\n"
REGISTRATION_CALL = "register_knowledge_checks(app)\n"

MAINTENANCE_PY = '''"""Knowledge maintenance planning and execution behavior.

register_knowledge_checks(app) runs where the app is built. It turns on Cayu's
ready-made upkeep, which runs no model: once an entry's valid-until date has
passed, the agent sees it marked "May be out of date" and a person finds it with
`uv run --no-sync cayu knowledge flags list`. Entries without a date are never
flagged, so the agent's prompt also asks it to say what each note rests on and
until when it holds. To turn the upkeep off, delete the knowledge_upkeep(app) line.

To have more rechecked, register your own checks here. A check reads again what
an entry rests on and says still correct, wrong (a flag on that revision) or
can't tell. Flags are kept for people in the
notice store open_application_stores builds beside the project's other stores. See
`uv run --no-sync cayu guide knowledge-upkeep`.
"""

from cayu import CayuApp
from cayu.knowledge.upkeep import knowledge_upkeep


def register_knowledge_checks(app: CayuApp) -> None:
    """Register the checks run on kept knowledge before the agent sees it."""

    knowledge_upkeep(app)
'''
