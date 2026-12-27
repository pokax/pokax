"""Run the same JAX benchmark on XLA or the optional IREE Vulkan backend."""

from __future__ import annotations

from functools import partial

import jax


class Xla:
    @property
    def device(self):
        return jax.devices()[0].device_kind

    @property
    def name(self):
        return jax.default_backend()

    put = staticmethod(partial(jax.device_put, may_alias=False))
    get = staticmethod(jax.device_get)
    wait = staticmethod(jax.block_until_ready)

    @staticmethod
    def compile(fn, *examples):
        return jax.jit(fn).lower(*examples).compile()


class Vulkan:
    """Use JAX's exported pytree ABI and IREE's synchronous Vulkan entry point."""

    name = "iree-vulkan"

    def __init__(self, index: int, target: str):
        import iree.compiler as compiler
        import iree.runtime as runtime

        devices = runtime.get_driver("vulkan").query_available_devices()
        if not 0 <= index < len(devices):
            raise ValueError(f"Vulkan device {index} unavailable. Found {devices}")
        info = devices[index]
        self.device = info["name"]
        self.target = target
        self.compiler = compiler
        self.runtime = runtime
        self.config = runtime.Config(device=runtime.get_device("vulkan://" + info["path"]))

    def put(self, tree):
        return jax.tree.map(partial(self.runtime.asdevicearray, self.config.device), tree)

    @staticmethod
    def wait(tree):
        # IREE's default sync ABI waits for completion before main returns.
        return tree

    @staticmethod
    def get(tree):
        return jax.tree.map(lambda x: x.to_host(), tree)

    def compile(self, fn, *examples):
        from jax import export

        exported = export.export(jax.jit(fn))(*examples)
        code = self.compiler.compile_str(
            exported.mlir_module(),
            input_type="stablehlo",
            target_backends=["vulkan-spirv"],
            extra_args=["--iree-vulkan-target=" + self.target],
        )
        module = self.runtime.VmModule.copy_buffer(self.config.vm_instance, code)
        program = self.runtime.load_vm_module(module, config=self.config)

        def run(*args):
            inputs = jax.tree.leaves(args)
            outputs = program.main(*(inputs[i] for i in exported.module_kept_var_idx))
            if len(exported.out_avals) == 1:
                outputs = [outputs]
            return exported.out_tree.unflatten(outputs)

        return run
