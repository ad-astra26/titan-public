"""The spine-export state must exist on EVERY `EngramStore`, however built."""
import ast
import inspect

from titan_hcl.synthesis.engram_store import EngramStore


def _bare_store():
    """Exactly what the three existing test modules do."""
    return EngramStore.__new__(EngramStore)


def test_a_store_built_without_init_has_the_boot_default():
    s = _bare_store()
    # Boot default: a store that has never exported must export FULLY once.
    assert s.spine_export_mode() == "full"
    assert s.spine_needs_export() is True
    assert s.spine_dirty_pks() == set()
    assert s.spine_full_reasons() == {}


def test_a_store_built_without_init_is_fully_operable():
    """Not just readable — the whole clear/mark/export cycle must work."""
    s = _bare_store()
    s.begin_spine_export()
    assert s.spine_export_mode() == "none", (
        "a completed export must leave nothing to do")
    s.mark_spine_dirty("create_concept")
    assert s.spine_export_mode() == "full"
    assert s.spine_full_reasons() == {"create_concept": 1}


def test_two_stores_do_not_share_mutable_spine_state():
    """The trap the lazy container must NOT introduce: a mutable default on the class is shared by every instance,
    which would make one store's pending export visible in another's.
    """
    a, b = _bare_store(), _bare_store()
    a.begin_spine_export()
    b.begin_spine_export()
    a.mark_spine_dirty("create_concept")
    assert a.spine_full_reasons() == {"create_concept": 1}
    assert b.spine_full_reasons() == {}, (
        "spine state is SHARED between stores — a mutable class attribute")
    assert b.spine_export_mode() == "none"


def test_the_state_has_exactly_one_home():
    """The structural guard. `__init__` may not assign spine fields directly: the moment it does, the next field is
    invisible to `__new__` again and this whole class of failure is back.
    """
    src = inspect.getsource(EngramStore.__init__)
    tree = ast.parse(inspect.cleandoc(src))
    offenders = []
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        for t in targets:
            if (isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name) and t.value.id == "self"
                    and t.attr.startswith("_spine")):
                offenders.append(t.attr)
    assert not offenders, (
        f"__init__ assigns spine state directly: {sorted(set(offenders))} — an "
        "instance built any other way will not have it. Put it in the lazy "
        "state container instead.")
