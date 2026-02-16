"""Generate a dummy labeled dataset with 200 samples for initial testing."""

import csv
import random
from pathlib import Path

RELEVANT_SENTENCES = [
    "The financial report indicates a significant increase in quarterly revenue.",
    "Patient outcomes improved dramatically after the new treatment protocol.",
    "The contract terms specify delivery within 30 business days.",
    "Risk assessment shows moderate exposure to market volatility.",
    "The experimental results confirm the hypothesis with p-value less than 0.05.",
    "Budget allocation for the project has been approved by the board.",
    "Compliance requirements mandate quarterly audits of all departments.",
    "The proposed merger would create synergies worth approximately $2 billion.",
    "Clinical trial data shows 85% efficacy rate in the treatment group.",
    "The regulatory framework requires disclosure of all material risks.",
    "Revenue projections for next quarter exceed analyst expectations.",
    "The audit committee identified three areas requiring immediate attention.",
    "Strategic partnerships will drive growth in emerging markets.",
    "The defendant's testimony corroborates the plaintiff's account of events.",
    "Environmental impact assessment reveals minimal ecological disruption.",
    "The technology roadmap outlines key milestones for product delivery.",
    "Investment returns have consistently outperformed the benchmark index.",
    "The settlement agreement includes confidentiality provisions.",
    "Quality control metrics show improvement across all manufacturing lines.",
    "The research findings have significant implications for public health policy.",
    "Annual performance review indicates exceeding all key performance indicators.",
    "The patent application covers novel methods of data encryption.",
    "Supply chain analysis reveals potential bottlenecks in raw material sourcing.",
    "The board resolution authorizes the issuance of new equity shares.",
    "Customer satisfaction scores have reached an all-time high this quarter.",
    "The feasibility study recommends proceeding with Phase 2 of the project.",
    "Incident response procedures were activated following the security breach.",
    "The due diligence process uncovered several previously undisclosed liabilities.",
    "Operational efficiency improved by 15% following process optimization.",
    "The intellectual property portfolio includes 47 active patents.",
]

IRRELEVANT_SENTENCES = [
    "The weather today is expected to be partly cloudy with mild temperatures.",
    "Please remember to update your email signature with the new company logo.",
    "The office cafeteria will be closed for renovations next week.",
    "Happy birthday to all employees celebrating this month!",
    "Don't forget to submit your timesheets by end of day Friday.",
    "The parking lot will be resurfaced over the weekend.",
    "Team building event scheduled for next Thursday afternoon.",
    "New vending machines have been installed on the third floor.",
    "Please keep the kitchen area clean after using the microwave.",
    "The annual company picnic will be held at Central Park.",
    "Reminder to water the office plants while the admin is on vacation.",
    "Lost and found: a blue umbrella was left in the conference room.",
    "The elevator will be out of service for maintenance on Tuesday.",
    "Free yoga classes are now available every Wednesday at noon.",
    "Please return all borrowed library books by the end of the month.",
    "The office will close early at 3 PM on Friday for the holiday.",
    "New coffee pods are available in the break room supply closet.",
    "Staff appreciation lunch will be catered by the Italian restaurant.",
    "Reminder to update your emergency contact information in HR portal.",
    "The printer on floor 4 is currently out of toner.",
    "Company softball team practice is every Tuesday evening.",
    "Please RSVP for the retirement party by end of this week.",
    "The building's fire alarm system will be tested tomorrow morning.",
    "Carpool sign-up sheet is posted on the bulletin board.",
    "Holiday decorating contest entries are due by December 15th.",
    "The water cooler near reception has been replaced with a new unit.",
    "Casual dress code is in effect every Friday.",
    "Lost: a set of car keys with a red keychain in the lobby area.",
    "The recycling bins have been moved to the end of each hallway.",
    "Office supply orders should be submitted through the new portal.",
]

random.seed(42)

output_path = Path(__file__).parent / "storage" / "datasets" / "dummy_dataset.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

rows = []
page_num = 1

# Generate ~100 relevant sentences spread across pages
for i in range(100):
    sentence = random.choice(RELEVANT_SENTENCES)
    # Add slight variation
    variations = [
        f"{sentence}",
        f"Furthermore, {sentence.lower()}",
        f"It is noted that {sentence.lower()}",
        f"According to the analysis, {sentence.lower()}",
    ]
    rows.append({
        "page": page_num,
        "sentence": random.choice(variations),
        "relevance": "relevant",
    })
    if (i + 1) % 5 == 0:
        page_num += 1

# Generate ~100 irrelevant sentences spread across pages
for i in range(100):
    sentence = random.choice(IRRELEVANT_SENTENCES)
    variations = [
        f"{sentence}",
        f"Also, {sentence.lower()}",
        f"Note: {sentence.lower()}",
        f"FYI - {sentence.lower()}",
    ]
    rows.append({
        "page": page_num,
        "sentence": random.choice(variations),
        "relevance": "irrelevant",
    })
    if (i + 1) % 5 == 0:
        page_num += 1

random.shuffle(rows)

with open(output_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["page", "sentence", "relevance"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Generated {len(rows)} samples -> {output_path}")
