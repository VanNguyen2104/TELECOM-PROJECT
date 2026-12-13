"""Line Coding & Channel Capacity Lab."""

SCHEMES = ("NRZ-L", "NRZ-I", "Manchester", "Differential Manchester", "AMI")


def _check_scheme(scheme):
    if scheme not in SCHEMES:
        raise ValueError(f"Unknown line code: {scheme}")
