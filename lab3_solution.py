from pyspark import SparkConf, SparkContext
import os
import sys
import shutil
import datetime
from collections import defaultdict


# ============================================================
# CẤU HÌNH
# ============================================================
BASE = sys.argv[1] if len(sys.argv) >= 2 else "file:///C:/Users/nguye/Downloads/Lab3/data"
OUTPUT_SPARK = sys.argv[2] if len(sys.argv) >= 3 else "file:///C:/Users/nguye/Downloads/Lab3/spark_output"
OUTPUT_LOCAL = sys.argv[3] if len(sys.argv) >= 4 else "./output"

MIN_COUNT_TASK1 = 5


# ============================================================
# SPARK
# ============================================================
def make_spark_context():
    conf = SparkConf().setAppName("DS200_Lab3_RDD_Pretty_Output").setMaster("local[*]")
    sc = SparkContext(conf=conf)
    sc.setLogLevel("ERROR")
    return sc


# ============================================================
# HÀM HỖ TRỢ
# ============================================================
def parse_movie(line):
    parts = line.strip().split(",", 2)
    movie_id = int(parts[0])
    title = parts[1]
    genres = parts[2].split("|")
    return movie_id, title, genres


def parse_rating(line):
    parts = line.strip().split(",")
    return int(parts[0]), int(parts[1]), float(parts[2]), int(parts[3])


def parse_user(line):
    parts = line.strip().split(",")
    return int(parts[0]), parts[1], int(parts[2]), int(parts[3]), parts[4]


def parse_occupation(line):
    parts = line.strip().split(",", 1)
    return int(parts[0]), parts[1].strip()


def short_title(title, width=42):
    if len(title) <= width:
        return title
    return title[:width - 3] + "..."


def avg_format(avg, count):
    if count == 0:
        return "NaN"
    return f"{avg:.4f}"


def get_ratings_rdd(sc):
    r1 = sc.textFile(f"{BASE}/ratings_1.txt").filter(lambda x: x.strip() != "").map(parse_rating)
    r2 = sc.textFile(f"{BASE}/ratings_2.txt").filter(lambda x: x.strip() != "").map(parse_rating)
    return r1.union(r2)


def get_age_group(age):
    if age < 18:
        return "Under 18"
    elif age < 25:
        return "18-24"
    elif age < 35:
        return "25-34"
    elif age < 45:
        return "35-44"
    elif age < 55:
        return "45-54"
    else:
        return "55+"


AGE_GROUPS = ["Under 18", "18-24", "25-34", "35-44", "45-54", "55+"]
GENDERS = ["F", "M"]


# ============================================================
# OUTPUT HELPERS
# ============================================================
def clean_local_output_folder():
    os.makedirs(OUTPUT_LOCAL, exist_ok=True)


def remove_spark_output_if_exists(sc, path):
    try:
        hadoop_conf = sc._jsc.hadoopConfiguration()
        fs = sc._jvm.org.apache.hadoop.fs.FileSystem.get(hadoop_conf)
        spark_path = sc._jvm.org.apache.hadoop.fs.Path(path)
        if fs.exists(spark_path):
            fs.delete(spark_path, True)
    except Exception as e:
        print(f"[WARN] Cannot remove old Spark output: {path}")
        print(f"[WARN] Reason: {e}")


def save_pretty_local(task_name, lines):
    clean_local_output_folder()
    local_file = os.path.join(OUTPUT_LOCAL, f"{task_name}.txt")
    with open(local_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[OK] Local file: {local_file}")


def save_spark_output(sc, task_name, lines):
    out_path = f"{OUTPUT_SPARK}/{task_name}"
    remove_spark_output_if_exists(sc, out_path)
    sc.parallelize(lines, 1).saveAsTextFile(out_path)
    print(f"[OK] Spark output: {out_path}")


def print_and_save(sc, task_name, pretty_lines, raw_lines=None):
    print("\n".join(pretty_lines))
    save_pretty_local(task_name, pretty_lines)

    if raw_lines is None:
        raw_lines = pretty_lines

    save_spark_output(sc, task_name, raw_lines)
    print("=" * 90)


def section_title(text):
    return [
        "",
        "=" * 90,
        f"{text:^90}",
        "=" * 90
    ]


# ============================================================
# BÀI 1
# ============================================================
def task1(sc):
    movie_titles = sc.textFile(f"{BASE}/movies.txt") \
        .filter(lambda x: x.strip() != "") \
        .map(parse_movie) \
        .map(lambda x: (x[0], x[1])) \
        .collectAsMap()

    movie_bc = sc.broadcast(movie_titles)
    ratings = get_ratings_rdd(sc)

    result = ratings.map(lambda x: (x[1], (x[2], 1))) \
        .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1])) \
        .map(lambda x: (
            x[0],
            movie_bc.value.get(x[0], "Unknown"),
            round(x[1][0] / x[1][1], 4),
            x[1][1]
        )) \
        .filter(lambda x: x[3] >= MIN_COUNT_TASK1) \
        .sortBy(lambda x: (-x[2], -x[3], x[1])) \
        .collect()

    pretty = section_title(f"BAI 1 - MOVIE RATING SUMMARY - MIN COUNT = {MIN_COUNT_TASK1}")
    pretty.append(f"{'Rank':<6} {'MovieID':<8} {'Title':<45} {'Avg':>8} {'Count':>8}")
    pretty.append("-" * 90)

    for i, (mid, title, avg, cnt) in enumerate(result, 1):
        pretty.append(f"{i:<6} {mid:<8} {short_title(title, 45):<45} {avg:>8.4f} {cnt:>8}")

    pretty.append("-" * 90)

    if result:
        best = result[0]
        pretty.append("Best movie:")
        pretty.append(f"  MovieID : {best[0]}")
        pretty.append(f"  Title   : {best[1]}")
        pretty.append(f"  Avg     : {best[2]:.4f}")
        pretty.append(f"  Count   : {best[3]}")
    else:
        pretty.append("No movie satisfies the minimum rating count.")

    raw = ["MovieID|Title|AvgRating|Count"]
    for mid, title, avg, cnt in result:
        raw.append(f"{mid}|{title}|{avg:.4f}|{cnt}")

    print_and_save(sc, "bai1_movie_rating", pretty, raw)


# ============================================================
# BÀI 2
# ============================================================
def task2(sc):
    movie_genres = sc.textFile(f"{BASE}/movies.txt") \
        .filter(lambda x: x.strip() != "") \
        .map(parse_movie) \
        .map(lambda x: (x[0], x[2])) \
        .collectAsMap()

    genre_bc = sc.broadcast(movie_genres)
    ratings = get_ratings_rdd(sc)

    result = ratings.flatMap(
        lambda x: [(g, (x[2], 1)) for g in genre_bc.value.get(x[1], [])]
    ).reduceByKey(
        lambda a, b: (a[0] + b[0], a[1] + b[1])
    ).map(
        lambda x: (x[0], round(x[1][0] / x[1][1], 4), x[1][1])
    ).sortBy(
        lambda x: (-x[1], -x[2], x[0])
    ).collect()

    pretty = section_title("BAI 2 - AVERAGE RATING BY GENRE")
    pretty.append(f"{'Rank':<6} {'Genre':<28} {'Avg Rating':>12} {'Total Ratings':>15}")
    pretty.append("-" * 90)

    for i, (genre, avg, cnt) in enumerate(result, 1):
        pretty.append(f"{i:<6} {genre:<28} {avg:>12.4f} {cnt:>15}")

    raw = ["Genre|AvgRating|Count"]
    for genre, avg, cnt in result:
        raw.append(f"{genre}|{avg:.4f}|{cnt}")

    print_and_save(sc, "bai2_genre_rating", pretty, raw)


# ============================================================
# BÀI 3
# ============================================================
def task3(sc):
    users = sc.textFile(f"{BASE}/users.txt") \
        .filter(lambda x: x.strip() != "") \
        .map(parse_user)

    user_gender = users.map(lambda x: (x[0], x[1])).collectAsMap()
    gender_bc = sc.broadcast(user_gender)

    movie_titles = sc.textFile(f"{BASE}/movies.txt") \
        .filter(lambda x: x.strip() != "") \
        .map(parse_movie) \
        .map(lambda x: (x[0], x[1])) \
        .collectAsMap()

    movie_bc = sc.broadcast(movie_titles)
    ratings = get_ratings_rdd(sc)

    raw_result = ratings.map(
        lambda x: ((x[1], gender_bc.value.get(x[0], "Unknown")), (x[2], 1))
    ).reduceByKey(
        lambda a, b: (a[0] + b[0], a[1] + b[1])
    ).map(
        lambda x: (x[0][0], x[0][1], round(x[1][0] / x[1][1], 4), x[1][1])
    ).collect()

    grouped = defaultdict(dict)
    for mid, gender, avg, cnt in raw_result:
        grouped[mid][gender] = (avg, cnt)

    result = []
    for mid in sorted(grouped.keys()):
        for gender in GENDERS:
            if gender in grouped[mid]:
                avg, cnt = grouped[mid][gender]
            else:
                avg, cnt = 0.0, 0
            result.append((mid, movie_bc.value.get(mid, "Unknown"), gender, avg, cnt))

    pretty = section_title("BAI 3 - MOVIE RATING BY GENDER")
    pretty.append(f"{'MovieID':<8} {'Title':<42} {'Gender':<8} {'Avg':>8} {'Count':>8}")
    pretty.append("-" * 90)

    current_mid = None
    for mid, title, gender, avg, cnt in result:
        if current_mid is not None and current_mid != mid:
            pretty.append("-" * 90)
        current_mid = mid

        avg_str = avg_format(avg, cnt)
        pretty.append(f"{mid:<8} {short_title(title, 42):<42} {gender:<8} {avg_str:>8} {cnt:>8}")

    raw = ["MovieID|Title|Gender|AvgRating|Count"]
    for mid, title, gender, avg, cnt in result:
        raw.append(f"{mid}|{title}|{gender}|{avg_format(avg, cnt)}|{cnt}")

    print_and_save(sc, "bai3_gender_rating", pretty, raw)


# ============================================================
# BÀI 4
# ============================================================
def task4(sc):
    users = sc.textFile(f"{BASE}/users.txt") \
        .filter(lambda x: x.strip() != "") \
        .map(parse_user)

    user_age_group = users.map(lambda x: (x[0], get_age_group(x[2]))).collectAsMap()
    age_bc = sc.broadcast(user_age_group)

    movie_titles = sc.textFile(f"{BASE}/movies.txt") \
        .filter(lambda x: x.strip() != "") \
        .map(parse_movie) \
        .map(lambda x: (x[0], x[1])) \
        .collectAsMap()

    movie_bc = sc.broadcast(movie_titles)
    ratings = get_ratings_rdd(sc)

    raw_result = ratings.map(
        lambda x: ((x[1], age_bc.value.get(x[0], "Unknown")), (x[2], 1))
    ).reduceByKey(
        lambda a, b: (a[0] + b[0], a[1] + b[1])
    ).map(
        lambda x: (x[0][0], x[0][1], round(x[1][0] / x[1][1], 4), x[1][1])
    ).collect()

    grouped = defaultdict(dict)
    for mid, age_group, avg, cnt in raw_result:
        grouped[mid][age_group] = (avg, cnt)

    result = []
    for mid in sorted(grouped.keys()):
        for age_group in AGE_GROUPS:
            if age_group in grouped[mid]:
                avg, cnt = grouped[mid][age_group]
            else:
                avg, cnt = 0.0, 0
            result.append((mid, movie_bc.value.get(mid, "Unknown"), age_group, avg, cnt))

    pretty = section_title("BAI 4 - MOVIE RATING BY AGE GROUP")
    pretty.append(f"{'MovieID':<8} {'Title':<42} {'Age Group':<12} {'Avg':>8} {'Count':>8}")
    pretty.append("-" * 90)

    current_mid = None
    for mid, title, age_group, avg, cnt in result:
        if current_mid is not None and current_mid != mid:
            pretty.append("-" * 90)
        current_mid = mid

        avg_str = avg_format(avg, cnt)
        pretty.append(f"{mid:<8} {short_title(title, 42):<42} {age_group:<12} {avg_str:>8} {cnt:>8}")

    raw = ["MovieID|Title|AgeGroup|AvgRating|Count"]
    for mid, title, age_group, avg, cnt in result:
        raw.append(f"{mid}|{title}|{age_group}|{avg_format(avg, cnt)}|{cnt}")

    print_and_save(sc, "bai4_age_group_rating", pretty, raw)


# ============================================================
# BÀI 5
# ============================================================
def task5(sc):
    occupation_map = sc.textFile(f"{BASE}/occupation.txt") \
        .filter(lambda x: x.strip() != "") \
        .map(parse_occupation) \
        .collectAsMap()

    occ_bc = sc.broadcast(occupation_map)

    user_occ = sc.textFile(f"{BASE}/users.txt") \
        .filter(lambda x: x.strip() != "") \
        .map(parse_user) \
        .map(lambda x: (x[0], occ_bc.value.get(x[3], "Unknown"))) \
        .collectAsMap()

    user_occ_bc = sc.broadcast(user_occ)
    ratings = get_ratings_rdd(sc)

    result = ratings.map(
        lambda x: (user_occ_bc.value.get(x[0], "Unknown"), (x[2], 1))
    ).reduceByKey(
        lambda a, b: (a[0] + b[0], a[1] + b[1])
    ).map(
        lambda x: (x[0], round(x[1][0] / x[1][1], 4), x[1][1])
    ).sortBy(
        lambda x: (-x[1], -x[2], x[0])
    ).collect()

    pretty = section_title("BAI 5 - AVERAGE RATING BY OCCUPATION")
    pretty.append(f"{'Rank':<6} {'Occupation':<32} {'Avg Rating':>12} {'Total Ratings':>15}")
    pretty.append("-" * 90)

    for i, (occ, avg, cnt) in enumerate(result, 1):
        pretty.append(f"{i:<6} {occ:<32} {avg:>12.4f} {cnt:>15}")

    raw = ["Occupation|AvgRating|Count"]
    for occ, avg, cnt in result:
        raw.append(f"{occ}|{avg:.4f}|{cnt}")

    print_and_save(sc, "bai5_occupation_rating", pretty, raw)


# ============================================================
# BÀI 6
# ============================================================
def task6(sc):
    ratings = get_ratings_rdd(sc)

    result = ratings.map(
        lambda x: (datetime.datetime.fromtimestamp(x[3]).year, (x[2], 1))
    ).reduceByKey(
        lambda a, b: (a[0] + b[0], a[1] + b[1])
    ).map(
        lambda x: (x[0], round(x[1][0] / x[1][1], 4), x[1][1])
    ).sortBy(
        lambda x: x[0]
    ).collect()

    pretty = section_title("BAI 6 - AVERAGE RATING BY YEAR")
    pretty.append(f"{'Year':<10} {'Avg Rating':>15} {'Total Ratings':>18}")
    pretty.append("-" * 90)

    for year, avg, cnt in result:
        pretty.append(f"{year:<10} {avg:>15.4f} {cnt:>18}")

    raw = ["Year|AvgRating|Count"]
    for year, avg, cnt in result:
        raw.append(f"{year}|{avg:.4f}|{cnt}")

    print_and_save(sc, "bai6_year_rating", pretty, raw)


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    sc = make_spark_context()

    try:
        task1(sc)
        task2(sc)
        task3(sc)
        task4(sc)
        task5(sc)
        task6(sc)
    finally:
        sc.stop()