#!/usr/bin/env python3
"""Converts the NURBS surfaces of an OpenGL Performer ASCII file (.pfa) into Open Inventor (ASCII).

Only NurbsSurface nodes are converted, with their trim loops (NurbCurve2d), in the order of the file.
Tessellations (GeoSets), materials, and the matrix of each surface (Performer's z-up against the
y-up of Inventor) are left out, as in the scenes of data/ that exist in both formats. Control points
are taken as homogeneous (x, y, z, w), as Inventor's Coordinate4 and ProfileCoordinate3 expect them.
"""
import argparse
import re
import sys

NURBSSURFACE = 23
NURBCURVE2D = 24


def sections(text):
    """Sections of a file: name ("Curve2d 3", "Node 0") and its lines without comments."""
    result, name = {}, None
    for line in text.splitlines():
        head = re.match(r"^#-+ (.*)$", line)
        if head:
            name = head.group(1).strip()
            result[name] = []
        elif name is not None:
            data = line.split("#", 1)[0].split()
            if data:
                result[name].append(data)
    return result


def curve(lines, index):
    """A trim curve: control points (u, v, w) and knots."""
    if NURBCURVE2D != int(lines[0][0]):
        raise ValueError(
            "curve %i: kind %s is not a NURBS curve" % (index, lines[0][0])
        )
    n = int(
        lines[7][0]
    )  # after the kind, an offset and a matrix (four rows), and the range
    points = [[float(x) for x in row[:3]] for row in lines[8 : 8 + n]]
    k = int(lines[8 + n][0])
    knots = [float(row[0]) for row in lines[9 + n : 9 + n + k]]
    if len(points) != n or len(knots) != k or k <= n:
        raise ValueError("curve %i: %i points and %i knots" % (index, n, k))
    return points, knots


def surface(lines, index):
    """A NURBS surface: control points (row by row, u first), knots in u and v, and trim loops."""
    nloops = int(
        lines[9][0]
    )  # after the kind, an offset and a matrix, ids, range, handedness
    loops, row = [], 11  # after the geostate
    for _ in range(nloops):
        count = int(lines[row][0])
        loops.append([int(r[0]) for r in lines[row + 1 : row + 1 + count]])
        row += 1 + count
    row += nloops  # closed flags
    ku, kv, nu, nv = (int(x) for x in lines[row][:4])
    points = [
        [float(x) for x in r[:4]] for r in lines[row + 1 : row + 1 + nu * nv]
    ]
    knots = [
        float(r[0])
        for r in lines[row + 1 + nu * nv : row + 1 + nu * nv + ku + kv]
    ]
    if len(points) != nu * nv or len(knots) != ku + kv:
        raise ValueError(
            "surface %i: %i of %i points, %i of %i knots"
            % (index, len(points), nu * nv, len(knots), ku + kv)
        )
    return {
        "nu": nu,
        "nv": nv,
        "points": points,
        "uknots": knots[:ku],
        "vknots": knots[ku:],
        "loops": loops,
    }


def numbers(values, per, indent):
    """Values as an Inventor list: per values in a row."""
    rows = [", ".join(values[i : i + per]) for i in range(0, len(values), per)]
    return "[ " + (",\n" + indent).join(rows) + " ]"


def write(out, surfaces, curves):
    out.write("#Inventor V2.1 ascii\n\n")
    for s in surfaces:
        out.write("Separator {\n")
        for j, loop in enumerate(s["loops"]):
            for i, c in enumerate(loop):
                points, knots = curves[c]
                linkage = (
                    "ADD_TO_CURRENT"
                    if 0 < i
                    else ("START_FIRST" if 0 == j else "START_NEW")
                )
                rational = any(1.0 != p[2] for p in points)
                values = [
                    (
                        "%.9g %.9g %.9g" % tuple(p)
                        if rational
                        else "%.9g %.9g" % tuple(p[:2])
                    )
                    for p in points
                ]
                out.write("  ProfileCoordinate%i {\n" % (3 if rational else 2))
                out.write("    point %s\n  }\n" % numbers(values, 1, "      "))
                out.write("  NurbsProfile {\n")
                out.write(
                    "    index %s\n"
                    % numbers(
                        [str(k) for k in range(len(points))], 8, "      "
                    )
                )
                out.write("    linkage %s\n" % linkage)
                out.write(
                    "    knotVector %s\n  }\n"
                    % numbers(["%.9g" % k for k in knots], 8, "      ")
                )
        rational = any(1.0 != p[3] for p in s["points"])
        values = [
            (
                "%.9g %.9g %.9g %.9g" % tuple(p)
                if rational
                else "%.9g %.9g %.9g" % tuple(p[:3])
            )
            for p in s["points"]
        ]
        out.write("  Coordinate%i {\n" % (4 if rational else 3))
        out.write("    point %s\n  }\n" % numbers(values, 1, "      "))
        out.write("  NurbsSurface {\n")
        out.write(
            "    numUControlPoints %i\n    numVControlPoints %i\n"
            % (s["nu"], s["nv"])
        )
        out.write(
            "    uKnotVector %s\n"
            % numbers(["%.9g" % k for k in s["uknots"]], 8, "      ")
        )
        out.write(
            "    vKnotVector %s\n  }\n}\n"
            % numbers(["%.9g" % k for k in s["vknots"]], 8, "      ")
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pfa", help="OpenGL Performer ASCII file")
    parser.add_argument(
        "iv",
        nargs="?",
        help="Open Inventor file to write (default: standard output)",
    )
    args = parser.parse_args()
    with open(args.pfa) as f:
        parts = sections(f.read())
    curves = {}
    for name, lines in parts.items():
        m = re.match(r"^Curve2d (\d+)$", name)
        if m:
            curves[int(m.group(1))] = curve(lines, int(m.group(1)))
    surfaces, ignored = [], {}
    for name in sorted(
        (n for n in parts if re.match(r"^Node \d+$", n)),
        key=lambda n: int(n.split()[1]),
    ):
        kind = int(parts[name][0][0])
        if NURBSSURFACE == kind:
            surfaces.append(surface(parts[name], int(name.split()[1])))
        else:
            ignored[kind] = ignored.get(kind, 0) + 1
    if not surfaces:
        sys.exit("ERROR: no NURBS surface in %s" % args.pfa)
    if args.iv:
        with open(args.iv, "w") as out:
            write(out, surfaces, curves)
    else:
        write(sys.stdout, surfaces, curves)
    nloops = sum(len(s["loops"]) for s in surfaces)
    other = ", ".join(
        "%i of kind %i" % (n, k) for k, n in sorted(ignored.items())
    )
    sys.stderr.write(
        "%s: %i surfaces, %i trim loops; other nodes: %s\n"
        % (args.pfa, len(surfaces), nloops, other or "none")
    )


if __name__ == "__main__":
    main()
