import pickle, io
ALLOW = ("numpy", "builtins", "collections", "_codecs", "copyreg")
class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in ALLOW and not name.startswith("__") :
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")
def load(path):
    with open(path, "rb") as f: return SafeUnpickler(f).load()
