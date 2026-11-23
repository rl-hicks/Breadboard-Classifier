"""Small line-oriented pickers shared only by the interactive menu."""

from __future__ import annotations

import math


class _Cancel(Exception):
    pass


class _Back(Exception):
    pass


def _ask(label: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    value = input(f"{label}{suffix}: ").strip()
    if value.lower() in ("q", "cancel"):
        raise _Cancel
    if value.lower() in ("b", "back"):
        raise _Back
    return value or (default if default is not None else "")


def _yes(label: str) -> bool:
    while True:
        value = _ask(label + " (y/n)", "n").lower()
        if value in ("y", "yes", "n", "no"):
            return value in ("y", "yes")
        print("Enter y or n; b goes back, q cancels.")


def _number(label: str, default: float, *, lower=0, upper=math.inf, integer=False):
    while True:
        value = _ask(label, str(default))
        try:
            number = int(value) if integer else float(value)
            if math.isfinite(number) and lower <= number <= upper:
                return number
        except (ValueError, OverflowError):
            pass
        print(
            f"Enter a finite {'whole ' if integer else ''}number from {lower} to {upper}."
        )


def pick(
    labels: list[str],
    label: str = "Select a number",
    *,
    multiple: bool = False,
    minimum: int = 1,
    custom: str | None = None,
    page_size: int = 12,
    default: int | None = None,
) -> list[int] | None:
    """Return original indices; None means the numbered custom-path option.

    Filtering preserves original numbers. Selections may span pages; multi-select
    accepts comma-separated numbers or inclusive ranges. Never lists every image
    in a large split at once.
    """
    page, query = 0, ""
    while True:
        matches = [i for i, text in enumerate(labels) if query.lower() in text.lower()]
        pages = max(1, math.ceil(len(matches) / page_size))
        page = min(page, pages - 1)
        if not matches:
            print("No matching entries.")
        for index in matches[page * page_size : (page + 1) * page_size]:
            print(f" {index + 1}. {labels[index]}")
        if custom:
            print(f" 0. {custom}")
        print(
            f"Page {page + 1}/{pages}. n/p: next/previous; /text: filter; "
            "/: clear filter; b: back; q: cancel."
        )
        visible = matches[page * page_size : (page + 1) * page_size]
        suggested = default if default in visible else None
        if suggested is None and len(matches) == 1 and minimum == 1:
            suggested = matches[0]
        value = _ask(label, str(suggested + 1) if suggested is not None else None)
        if value == "0" and custom:
            return None
        if value in ("n", "p"):
            page = max(0, min(pages - 1, page + (1 if value == "n" else -1)))
            continue
        if value.startswith("/"):
            query, page = value[1:], 0
            continue
        try:
            indices = []
            for part in value.split(","):
                if "-" in part and multiple:
                    first, last = map(int, part.split("-"))
                    if not 1 <= first <= last <= len(labels):
                        raise ValueError
                    indices.extend(range(first - 1, last))
                else:
                    indices.append(int(part) - 1)
            if (
                len(set(indices)) == len(indices)
                and all(i in matches for i in indices)
                and (len(indices) >= minimum if multiple else len(indices) == 1)
            ):
                return indices
        except ValueError:
            pass
        print(
            "Choose listed numbers"
            + (f" (at least {minimum})" if multiple else "")
            + ", or use b/q."
        )


def _select(
    labels: list[str],
    label="Select a number",
    *,
    multiple=False,
    default: int | None = None,
) -> list[int]:
    if not labels:
        raise ValueError("No available entries were found.")
    result = pick(
        labels, label, multiple=multiple, minimum=2 if multiple else 1, default=default
    )
    assert result is not None
    return result
