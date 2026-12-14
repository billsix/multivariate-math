"""Print pyproject.toml's dependencies and those of the named extras, one per line.

pip cannot install a project's dependencies without installing the project, so the
image's dependency layer (which runs before ``src/`` is copied in) and
``make update-pins`` give pip this list as a requirements file instead. Run it from the
directory holding ``pyproject.toml``; the arguments name the extras.
"""

import sys
import tomllib
from typing import Any


def requirements(pyproject: dict[str, Any], extras: list[str]) -> list[str]:
    """Return the project's dependencies, then those of each named extra, in order.

    Args:
        pyproject: the parsed ``pyproject.toml``.
        extras: names of ``[project.optional-dependencies]`` tables.

    Returns:
        The requirement strings, as written in the file.

    >>> parsed = {
    ...     "project": {
    ...         "dependencies": ["numpy"],
    ...         "optional-dependencies": {"gl": ["glfw"], "dev": ["ruff"]},
    ...     }
    ... }
    >>> requirements(parsed, ["gl"])
    ['numpy', 'glfw']
    """
    project: dict[str, Any] = pyproject["project"]
    return project["dependencies"] + [
        requirement
        for extra in extras
        for requirement in project["optional-dependencies"][extra]
    ]


def main() -> None:
    """Write the requirements for the extras named on the command line to stdout."""
    with open("pyproject.toml", "rb") as file:
        pyproject: dict[str, Any] = tomllib.load(file)
    sys.stdout.write("\n".join(requirements(pyproject, sys.argv[1:])) + "\n")


if __name__ == "__main__":
    main()
