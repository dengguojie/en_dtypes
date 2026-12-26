# Temporary cross-architecture probe for remaining published-dtype risks.
# Reports behavior without changing implementation or asserting a reference.

import argparse
import json
import platform
import warnings

import numpy as np
import en_dtypes as en


DTYPES = [
    ("float4_e2m1", en.float4_e2m1, 4),
    ("float4_e1m2", en.float4_e1m2, 4),
    ("float6_e2m3", en.float6_e2m3, 6),
    ("float6_e3m2", en.float6_e3m2, 6),
    ("float8_e8m0", en.float8_e8m0, 8),
    ("hifloat8", en.hifloat8, 8),
]
INTEGER_TARGETS = ("int8", "uint8", "int16", "uint16",
                   "int32", "uint32", "int64", "uint64")


def codes(value, dtype):
  return np.asarray(value, dtype=dtype).reshape(-1).view(np.uint8).tolist()


def longdouble_probe():
  midpoints = {
      "float4_e2m1": 1.25,
      "float4_e1m2": 1.125,
      "float6_e2m3": 1.0625,
      "float6_e3m2": 1.125,
      "float8_e8m0": 1.5,
      "hifloat8": 1.0625,
  }
  result = {}
  for name, dtype, _ in DTYPES:
    midpoint = np.longdouble(midpoints[name])
    inputs = {
        "below": np.nextafter(midpoint, np.longdouble(0)),
        "exact": midpoint,
        "above": np.nextafter(midpoint, np.longdouble(np.inf)),
    }
    result[name] = {}
    for label, value in inputs.items():
      try:
        with warnings.catch_warnings():
          warnings.simplefilter("ignore")
          scalar = dtype(value)
          array = np.array([value], dtype=np.longdouble).astype(dtype)
          zero_dim = np.array(value, dtype=np.longdouble).astype(dtype)
        result[name][label] = {
            "input": repr(value),
            "scalar": codes(scalar, dtype),
            "array": codes(array, dtype),
            "zero_dim": codes(zero_dim, dtype),
        }
      except Exception as exc:
        result[name][label] = {"error": f"{type(exc).__name__}: {exc}"}
  return result


def integer_cast_probe():
  result = {}
  for name, dtype, bits in DTYPES:
    if name == "float8_e8m0":
      continue  # Explicitly excluded from the remaining work.
    source = np.arange(1 << bits, dtype=np.uint8).view(dtype)
    result[name] = {}
    for target in INTEGER_TARGETS:
      try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
          warnings.simplefilter("ignore")
          converted = source.astype(getattr(np, target))
        result[name][target] = [int(value) for value in converted]
      except Exception as exc:
        result[name][target] = {"error": f"{type(exc).__name__}: {exc}"}
  return result


def unaligned_probe():
  result = {}
  values = [0.0, -0.0, 1.0, -1.0, 1.5, np.nan, np.inf, -np.inf]
  for source_name in ("float64", "float32", "longdouble"):
    source_dtype = getattr(np, source_name)
    result[source_name] = {}
    for name, dtype, _ in DTYPES:
      try:
        aligned = np.array(values, dtype=source_dtype)
        offset = 1
        buffer = np.zeros(aligned.nbytes + offset, dtype=np.uint8)
        unaligned = buffer[offset:].view(source_dtype)
        unaligned[:] = aligned
        assert not unaligned.flags.aligned
        with np.errstate(all="ignore"), warnings.catch_warnings():
          warnings.simplefilter("ignore")
          expected = aligned.astype(dtype)
          actual = unaligned.astype(dtype)
        result[source_name][name] = {
            "matches_aligned": bool(np.array_equal(
                actual.view(np.uint8), expected.view(np.uint8))),
            "aligned_codes": codes(expected, dtype),
            "unaligned_codes": codes(actual, dtype),
        }
      except Exception as exc:
        result[source_name][name] = {"error": f"{type(exc).__name__}: {exc}"}
  return result


def dot_probe():
  result = {}
  for name, dtype, _ in DTYPES:
    cases = []
    for length in (1, 3, 17, 64, 257):
      for seed in range(6):
        rng = np.random.default_rng(seed)
        a = rng.normal(0, 0.25, length).astype(np.float32).astype(dtype)
        b = rng.normal(0, 0.25, length).astype(np.float32).astype(dtype)
        try:
          value = np.dot(a, b)
          cases.append({
              "length": length,
              "seed": seed,
              "code": codes(value, dtype),
              "value": float(value),
          })
        except Exception as exc:
          cases.append({
              "length": length,
              "seed": seed,
              "error": f"{type(exc).__name__}: {exc}",
          })
    result[name] = cases
  return result


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  info = np.finfo(np.longdouble)
  report = {
      "platform": platform.platform(),
      "machine": platform.machine(),
      "numpy": np.__version__,
      "en_dtypes": en.__file__,
      "longdouble": {
          "bits": info.bits,
          "eps": str(info.eps),
          "minexp": info.minexp,
          "maxexp": info.maxexp,
      },
      "longdouble_casts": longdouble_probe(),
      "integer_casts": integer_cast_probe(),
      "unaligned_casts": unaligned_probe(),
      "dot": dot_probe(),
  }
  with open(args.output, "w", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")
  print(json.dumps({
      "machine": report["machine"],
      "output": args.output,
      "longdouble_types": len(report["longdouble_casts"]),
      "integer_types": len(report["integer_casts"]),
      "unaligned_sources": len(report["unaligned_casts"]),
      "dot_types": len(report["dot"]),
  }, indent=2))


if __name__ == "__main__":
  main()
