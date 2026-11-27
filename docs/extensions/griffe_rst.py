# SPDX-License-Identifier: CECILL-2.1
"""Griffe extension: render the reStructuredText of the docstrings in Markdown.

The docstrings of digitopo follow numpydoc, which uses a little
reStructuredText: Sphinx roles (``:func:`name```), the directives
``.. note::`` and ``.. warning::``, and ``::`` before a literal block.
mkdocstrings renders docstrings as Markdown, so this extension rewrites
these constructs when the docs are built. The source files are not changed.

* A role becomes a link to the documented object when its target is in
  the package and has a docstring, and inline code otherwise.
* ``.. note::`` and ``.. warning::`` become Material admonitions.
* ``text::`` before an indented block becomes ``text:`` (the indented block
  is already a code block in Markdown).
"""

from __future__ import annotations

import re
from typing import Any

import griffe

_ROLE = re.compile(r":(?:py:)?(?:func|class|mod|attr|meth|data|exc|obj):`(~?)([^`]+)`")
_DIRECTIVE = re.compile(r"^(\s*)\.\. (note|warning)::[ \t]*(.*)$")


def _walk(obj: griffe.Object):
    yield obj
    for member in obj.members.values():
        if not member.is_alias:
            yield from _walk(member)


class RstToMarkdown(griffe.Extension):
    """Rewrite Sphinx roles and reST directives of the docstrings."""

    def on_package(self, *, pkg: griffe.Module, **kwargs: Any) -> None:
        objects = list(_walk(pkg))
        # Only the objects with a docstring get a heading (an anchor) in the pages.
        known = {obj.path for obj in objects if obj.docstring is not None}
        for obj in objects:
            if obj.docstring is not None:
                obj.docstring.value = self._convert(obj, obj.docstring.value, known)

    @staticmethod
    def _resolve(obj: griffe.Object, target: str, known: set[str]) -> str | None:
        scopes = []
        scope = obj if not obj.is_attribute else obj.parent
        while scope is not None:
            scopes.append(scope.path)
            scope = scope.parent
        for prefix in scopes:
            if f"{prefix}.{target}" in known:
                return f"{prefix}.{target}"
        return target if target in known else None

    def _convert(self, obj: griffe.Object, text: str, known: set[str]) -> str:
        def role(match: re.Match) -> str:
            short, target = match.group(1), match.group(2).strip()
            shown = target.rsplit(".", 1)[-1] if short else target
            path = self._resolve(obj, target, known)
            return f"[`{shown}`][{path}]" if path else f"`{shown}`"

        text = _ROLE.sub(role, text)
        lines = text.split("\n")
        out = []
        index = 0
        while index < len(lines):
            match = _DIRECTIVE.match(lines[index])
            if not match:
                out.append(lines[index])
                index += 1
                continue
            indent, kind, rest = match.groups()
            out.append(f"{indent}!!! {kind}")
            if rest:
                out.append(f"{indent}    {rest}")
            index += 1
            # The body: the following lines indented more than the directive.
            while index < len(lines) and (
                not lines[index].strip()
                or len(lines[index]) - len(lines[index].lstrip()) > len(indent)
            ):
                body = lines[index].strip()
                out.append(f"{indent}    {body}" if body else "")
                index += 1
        text = "\n".join(out)
        return re.sub(r"(\S)::\n", r"\1:\n", text)
