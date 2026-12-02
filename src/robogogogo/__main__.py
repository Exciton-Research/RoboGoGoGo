"""Launch the general robotics workflow workbench."""


def main(argv=None):
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["integrations"]:
        from .workbench.adapter_check import main as integration_main

        return integration_main(args[1:])
    if args[:1] == ["package"]:
        from .packages.cli import main as package_main

        return package_main(args[1:])
    from .workbench.workflows.__main__ import main as workbench_main

    return workbench_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
