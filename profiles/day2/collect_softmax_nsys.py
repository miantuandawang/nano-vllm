import csv
import subprocess
from pathlib import Path


ROOT = Path("/home/zhj/nano-vllm")

PROFILE_DIR = ROOT / "profiles" / "day2"

OUTPUT_FILE = (
    PROFILE_DIR
    / "softmax_nsys_summary.csv"
)


ROWS = [
    1,
    8,
    32,
    128,
    512,
]


WIDTHS = [
    128,
    1024,
    4096,
    8192,
]


PROVIDERS = [
    "triton",
    "naive",
    "torch",
]


def run_nsys_stats(
    report_file: Path,
):
    cmd = [
        "nsys",
        "stats",

        "--quiet",

        "--force-export=true",

        "--report",
        "cuda_gpu_kern_gb_sum:nvtx-name:base",

        "--format",
        "csv",

        "--output=-",

        str(report_file),
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )

    return result.stdout


def parse_nsys_csv(text: str):
    """
    Find the actual CSV header from nsys output.

    Expected header contains:

        GridXYZ
        BlockXYZ

    Then return:
        header
        rows
    """

    reader = csv.reader(
        text.splitlines()
    )

    all_rows = list(reader)

    header_index = None

    for i, row in enumerate(all_rows):
        if (
            "GridXYZ" in row
            and "BlockXYZ" in row
        ):
            header_index = i
            break

    if header_index is None:
        # Nsight emits no CSV at all when a report contains no captured GPU
        # kernel events. This is different from malformed CSV and should not
        # make the whole 60-profile collection abort.
        if not text.strip():
            return None, []

        preview = "\n".join(
            line for line in text.splitlines()
            if line.strip()
        )

        raise RuntimeError(
            "Could not find GridXYZ / BlockXYZ in nsys stats "
            "CSV output. Non-empty output was:\n"
            f"{preview[:1000]}"
        )

    header = all_rows[header_index]

    data_rows = []

    for row in all_rows[
        header_index + 1:
    ]:
        if not row:
            continue

        if len(row) != len(header):
            continue

        data_rows.append(row)

    return header, data_rows


def main():
    PROFILE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined_rows = []

    nsys_header = None

    empty_profiles = []

    expected_profiles = (
        len(ROWS)
        * len(WIDTHS)
        * len(PROVIDERS)
    )

    processed = 0

    for rows in ROWS:
        for width in WIDTHS:
            for provider in PROVIDERS:

                name = (
                    f"{provider}"
                    f"_r{rows}"
                    f"_w{width}"
                )

                report_file = (
                    PROFILE_DIR
                    / f"{name}.nsys-rep"
                )

                if not report_file.exists():
                    raise FileNotFoundError(
                        f"Missing profile: "
                        f"{report_file}"
                    )

                print(
                    f"[{processed + 1:02d}/"
                    f"{expected_profiles}] "
                    f"{provider:>6s} "
                    f"rows={rows:<3d} "
                    f"width={width:<4d}"
                )

                text = run_nsys_stats(
                    report_file
                )

                header, data = (
                    parse_nsys_csv(text)
                )

                if header is None or not data:
                    empty_profiles.append(report_file)
                    print(
                        f"  WARNING: no GPU kernel rows in "
                        f"{report_file.name}; skipping"
                    )
                    processed += 1
                    continue

                if nsys_header is None:
                    nsys_header = header

                elif header != nsys_header:
                    raise RuntimeError(
                        "Nsight CSV header changed "
                        f"for {report_file}"
                    )

                for kernel_row in data:
                    combined_rows.append(
                        [
                            provider,
                            rows,
                            width,
                            name,
                        ]
                        +
                        kernel_row
                    )

                processed += 1

    if nsys_header is None:
        raise RuntimeError(
            "No profile contained a CSV header with GridXYZ and "
            "BlockXYZ; cannot write a summary."
        )

    final_header = [
        "provider",
        "rows",
        "width",
        "group",
    ] + nsys_header

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            final_header
        )

        writer.writerows(
            combined_rows
        )

    print()
    print(
        "========================================"
    )

    print(
        f"Profiles processed: {processed}"
    )

    print(
        f"Kernel rows: {len(combined_rows)}"
    )

    print(
        f"Saved: {OUTPUT_FILE}"
    )

    if empty_profiles:
        print()
        print(
            "WARNING: profiles without captured GPU kernel rows:"
        )
        for report_file in empty_profiles:
            print(f"  - {report_file}")

    print(
        "========================================"
    )


if __name__ == "__main__":
    main()
