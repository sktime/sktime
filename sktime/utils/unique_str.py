"""String utilities for making strings unique."""


def _make_strings_unique(strlist, new_str, counter=1):
    """Make a list or tuple of strings unique by appending _int of occurrence.

    Parameters
    ----------
    strlist : list of unique strings
    new_str : str
        string to make unique

    Returns
    -------
    str
        new string with _int appended if not unique
    """
    assert len(strlist) == len(set(strlist)), "strlist must be unique"
    if new_str not in strlist:
        return new_str
    # The second element in the list should be appended with _2; search
    # for the first free suffix, preserving the base string exactly.
    counter = max(counter + 1, 2)
    while f"{new_str}_{counter}" in strlist:
        counter += 1
    return f"{new_str}_{counter}"
