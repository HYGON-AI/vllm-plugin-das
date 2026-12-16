"""Prepare GDN stages under their locks, then publish their bindings together."""

from contextlib import ExitStack, contextmanager

from hcu_adapter.extensions import ExtensionCommitError


class GdnInstallation(ExitStack):
    def __init__(self):
        super().__init__()
        self._changes = []
        self._stages = []

    def prepare(self, stage, label):
        self.enter_context(stage._lock)
        if stage._installing:
            stage._failure = f"recursive HCU {label} activation"
        stage.check_health()
        if stage._installed is not None:
            return False
        stage._installing = True
        self.callback(setattr, stage, "_installing", False)
        self._stages.append(stage)
        return True

    def bind(self, owner, name, value):
        original = getattr(owner, name)

        def restore():
            current = getattr(owner, name)
            if current is value:
                setattr(owner, name, original)
            if getattr(owner, name) is not original:
                raise RuntimeError(f"cannot restore GDN binding {name}")

        def publish(rollback):
            if getattr(owner, name) is not original:
                raise RuntimeError(f"GDN binding {name} changed during preflight")
            rollback.callback(restore)
            setattr(owner, name, value)

        self._changes.append(publish)

    def register(self, registry, target, replacement):
        name = target.__name__

        def restore():
            if registry.get(name) is replacement:
                del registry[name]
            if name in registry:
                raise RuntimeError(f"cannot restore GDN OOT slot {name}")

        def publish(rollback):
            if name in registry:
                raise RuntimeError(f"GDN OOT slot {name} changed during preflight")
            rollback.callback(restore)
            target.register_oot(replacement)
            if registry.get(name) is not replacement:
                raise RuntimeError(f"GDN OOT registration failed for {name}")

        self._changes.append(publish)

    @contextmanager
    def publish(self):
        rollback = ExitStack()
        try:
            for stage in self._stages:
                stage.check_health()
            for change in self._changes:
                change(rollback)
            for stage in self._stages:
                stage.check_health()
            yield
        except BaseException:
            try:
                rollback.close()
            except BaseException as error:
                raise ExtensionCommitError(f"GDN rollback failed: {error}") from error
            raise


@contextmanager
def installation(transaction):
    """Standalone stage installs use the same commit path as Adapter activation."""
    if transaction is not None:
        yield transaction
        return
    with GdnInstallation() as plan:
        yield plan
        with plan.publish():
            pass
