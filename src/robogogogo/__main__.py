"""Launch the general robotics workflow workbench."""


def main():
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "package":
        from .packages.cli import main as package_main

        return package_main(sys.argv[2:])
    from .workbench.workflows.__main__ import main as workbench_main

    return workbench_main()


if __name__ == "__main__":
    raise SystemExit(main())
