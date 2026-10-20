"""Exception hierarchy for the MRZ package."""


class MrzError(Exception):
    """Base class for all MRZ-domain errors."""


class MrzAlphabetError(MrzError):
    """A string contains characters outside the ICAO MRZ alphabet."""


class MrzFormatError(MrzError):
    """Lines do not match any known MRZ layout (line count / line length)."""
