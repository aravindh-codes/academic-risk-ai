"""Deterministic synthetic identities kept separate from academic model inputs."""

import hashlib
from itertools import product
from typing import Any

import numpy as np


IDENTITY_YEAR = 2026

MALE_FIRST_NAMES = (
    "Aarav", "Vivaan", "Aditya", "Arjun", "Sai", "Reyansh", "Ayaan", "Krishna",
    "Ishaan", "Rohan", "Karthik", "Rahul", "Siddharth", "Vikram", "Nikhil",
    "Akash", "Aman", "Anirudh", "Harsh", "Kabir", "Dev", "Dhruv", "Gaurav",
    "Kunal", "Manish", "Mohan", "Naveen", "Pranav", "Raj", "Rishi", "Sandeep",
    "Shreyas", "Tanmay", "Varun", "Yash", "Abhishek", "Ajay", "Ashwin",
    "Deepak", "Eshaan", "Jay", "Laksh", "Om", "Parth", "Sachin", "Tejas",
    "Uday", "Vinay", "Zain", "Bhavesh", "Chirag", "Darshan", "Girish",
    "Hemant", "Jatin", "Mayank", "Piyush", "Rajesh", "Sameer", "Tushar",
)

FEMALE_FIRST_NAMES = (
    "Aadhya", "Ananya", "Diya", "Saanvi", "Aarohi", "Ira", "Myra", "Anika",
    "Kavya", "Meera", "Priya", "Aditi", "Ishita", "Nisha", "Riya", "Sneha",
    "Tanvi", "Zoya", "Avni", "Bhavna", "Chitra", "Deepa", "Esha", "Gauri",
    "Hema", "Jaya", "Kiran", "Lavanya", "Maya", "Neha", "Pallavi", "Rekha",
    "Sakshi", "Tara", "Uma", "Vidya", "Yamini", "Amrita", "Charu", "Divya",
    "Farah", "Indira", "Jyoti", "Komal", "Madhuri", "Namrata", "Pooja",
    "Radhika", "Shreya", "Trisha", "Vani", "Ayesha", "Bina", "Garima",
    "Ishani", "Leela", "Mira", "Payal", "Saira", "Tanya",
)

LAST_NAMES = (
    "Agarwal", "Ahluwalia", "Banerjee", "Bansal", "Bhat", "Bhatia", "Chandra",
    "Chatterjee", "Chauhan", "Das", "Desai", "Dhawan", "Dixit", "Ghosh",
    "Gokhale", "Gupta", "Iyer", "Jain", "Joshi", "Kapoor", "Khanna", "Kohli",
    "Kulkarni", "Malhotra", "Menon", "Mishra", "Mukherjee", "Nair", "Naidu",
    "Pandey", "Patel", "Pillai", "Prasad", "Rao", "Reddy", "Saxena", "Sethi",
    "Shah", "Sharma", "Shetty", "Sinha", "Singh", "Talwar", "Thakur", "Trivedi",
    "Varma", "Verma", "Wadhwa", "Yadav", "Deshmukh", "Bose", "Dutta",
    "Kannan", "Kapur", "Lal", "Mehta", "Narayan", "Pawar", "Roy", "Sen",
)


def student_code_for_number(number: int) -> str:
    """Return the public synthetic student ID for a one-based sequence number."""
    if isinstance(number, bool) or int(number) != number or number < 1:
        raise ValueError("Student sequence numbers must be positive integers.")
    return f"STU{IDENTITY_YEAR}{int(number):04d}"


def _name_candidates(gender: str) -> tuple[str, ...]:
    if gender == "Female":
        first_names = FEMALE_FIRST_NAMES
    elif gender == "Male":
        first_names = MALE_FIRST_NAMES
    else:
        raise ValueError("Synthetic gender must be Female or Male.")
    return tuple(f"{first} {last}" for first, last in product(first_names, LAST_NAMES))


def generate_student_identity(
    number: int,
    gender: str,
    existing_names: set[str] | None = None,
) -> dict[str, str]:
    """Generate one deterministic, unique synthetic identity."""
    code = student_code_for_number(number)
    candidates = _name_candidates(gender)
    occupied = {name.casefold() for name in (existing_names or set())}
    offset = int.from_bytes(
        hashlib.sha256(f"{code}:{gender}".encode("utf-8")).digest()[:8],
        "big",
    ) % len(candidates)
    for step in range(len(candidates)):
        name = candidates[(offset + step) % len(candidates)]
        if name.casefold() not in occupied:
            return {
                "student_code": code,
                "full_name": name,
                "gender": gender,
            }
    raise ValueError(f"No unused synthetic {gender.lower()} name remains.")


def generate_student_identities(
    record_count: int,
    random_seed: int = 42,
) -> list[dict[str, Any]]:
    """Create stable student codes and unique names with balanced gender labels."""
    if isinstance(record_count, bool) or int(record_count) != record_count:
        raise ValueError("record_count must be a non-negative integer.")
    if record_count < 0:
        raise ValueError("record_count must be a non-negative integer.")
    if record_count > min(
        len(_name_candidates("Female")),
        len(_name_candidates("Male")),
    ) * 2:
        raise ValueError("record_count exceeds the available unique synthetic names.")
    if record_count == 0:
        return []

    rng = np.random.default_rng(random_seed)
    female_count = (record_count + 1) // 2
    genders = np.array(
        ["Female"] * female_count + ["Male"] * (record_count - female_count),
        dtype=object,
    )
    genders = genders[rng.permutation(record_count)]

    names_by_gender = {
        gender: rng.choice(
            _name_candidates(gender),
            size=int(np.count_nonzero(genders == gender)),
            replace=False,
        ).tolist()
        for gender in ("Female", "Male")
    }
    name_indices = {"Female": 0, "Male": 0}
    identities: list[dict[str, Any]] = []
    for index, gender_value in enumerate(genders, start=1):
        gender = str(gender_value)
        name = names_by_gender[gender][name_indices[gender]]
        name_indices[gender] += 1
        identities.append(
            {
                "student_code": student_code_for_number(index),
                "full_name": name,
                "gender": gender,
            }
        )
    return identities
