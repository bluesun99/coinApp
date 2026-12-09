import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray


COIN_DATA_DIR: Final = (
    Path(__file__).resolve().parent
    / "sample_images"
    / "sample_images"
    / "coins"
)
DIFF_DATA_DIR: Final = COIN_DATA_DIR.parent / "diff"
REQUIRED_ANSWER_COLUMNS: Final = (
    "file",
    "n_10",
    "n_50",
    "n_100",
    "n_500",
    "count",
    "total_won",
    "note",
)


@dataclass(frozen=True, slots=True)
class CoinCounts:
    n_10: int
    n_50: int
    n_100: int
    n_500: int

    @property
    def total_count(self) -> int:
        return self.n_10 + self.n_50 + self.n_100 + self.n_500

    @property
    def total_won(self) -> int:
        return (
            self.n_10 * 10
            + self.n_50 * 50
            + self.n_100 * 100
            + self.n_500 * 500
        )


@dataclass(frozen=True, slots=True)
class CoinAnswer:
    filename: str
    counts: CoinCounts
    count: int
    total_won: int
    note: str


@dataclass(frozen=True, slots=True)
class CoinExample:
    answer: CoinAnswer
    image_bgr: NDArray[np.uint8]


def decode_image(image_bytes: bytes, *, source: str = "이미지") -> NDArray[np.uint8]:
    if not image_bytes:
        raise ValueError(f"{source} 데이터가 비어 있습니다.")

    encoded_image = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{source}를 이미지로 읽을 수 없습니다.")

    return image


def load_coin_answers(csv_path: Path) -> tuple[CoinAnswer, ...]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as answer_file:
        reader = csv.DictReader(answer_file)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise ValueError(f"정답 CSV에 헤더가 없습니다: {csv_path}")
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError(f"정답 CSV에 중복된 열 이름이 있습니다: {csv_path}")

        missing_columns = set(REQUIRED_ANSWER_COLUMNS) - set(fieldnames)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"정답 CSV에 필요한 열이 없습니다 ({missing}): {csv_path}")

        answers: list[CoinAnswer] = []
        seen_filenames: set[str] = set()

        for line_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(
                    f"정답 CSV {line_number}행의 열 개수가 헤더와 다릅니다: {csv_path}"
                )

            filename = row["file"]
            if not filename or Path(filename).name != filename:
                raise ValueError(
                    f"정답 CSV {line_number}행의 파일 이름이 올바르지 않습니다."
                )
            if filename in seen_filenames:
                raise ValueError(
                    f"정답 CSV에 중복된 파일 이름이 있습니다: {filename}"
                )
            seen_filenames.add(filename)

            counts = CoinCounts(
                n_10=_parse_non_negative_int(row["n_10"], "n_10", line_number),
                n_50=_parse_non_negative_int(row["n_50"], "n_50", line_number),
                n_100=_parse_non_negative_int(row["n_100"], "n_100", line_number),
                n_500=_parse_non_negative_int(row["n_500"], "n_500", line_number),
            )
            count = _parse_non_negative_int(row["count"], "count", line_number)
            total_won = _parse_non_negative_int(
                row["total_won"], "total_won", line_number
            )
            note = row["note"]
            if note is None:
                raise ValueError(f"정답 CSV {line_number}행의 note 값이 없습니다.")

            if count != counts.total_count:
                raise ValueError(
                    f"정답 CSV {line_number}행의 count가 종류별 개수 합과 다릅니다."
                )
            if total_won != counts.total_won:
                raise ValueError(
                    f"정답 CSV {line_number}행의 total_won이 계산값과 다릅니다."
                )

            answers.append(
                CoinAnswer(
                    filename=filename,
                    counts=counts,
                    count=count,
                    total_won=total_won,
                    note=note,
                )
            )

    return tuple(answers)


def load_coin_examples(
    data_dir: Path = COIN_DATA_DIR,
) -> tuple[CoinExample, ...]:
    answers = load_coin_answers(data_dir / "answers.csv")
    examples: list[CoinExample] = []

    for answer in answers:
        image_path = data_dir / answer.filename
        try:
            image_bytes = image_path.read_bytes()
        except OSError as error:
            raise FileNotFoundError(
                f"동전 예제 이미지를 읽을 수 없습니다: {image_path}"
            ) from error

        examples.append(
            CoinExample(
                answer=answer,
                image_bgr=decode_image(image_bytes, source=str(image_path)),
            )
        )

    return tuple(examples)


def _parse_non_negative_int(value: str | None, column: str, line_number: int) -> int:
    try:
        parsed = int(value) if value is not None else -1
    except ValueError as error:
        raise ValueError(
            f"정답 CSV {line_number}행의 {column} 값이 정수가 아닙니다."
        ) from error

    if parsed < 0:
        raise ValueError(
            f"정답 CSV {line_number}행의 {column} 값은 0 이상이어야 합니다."
        )
    return parsed
