import os
import pandas as pd
import random

def generate_support_ticket_dataset(output_path="data/raw/support_tickets.csv", n_samples=3000):
    os.makedirs("data/raw", exist_ok=True)

    categories = {
        "Payment Issue": [
            "Payment failed but money deducted",
            "Card charged twice for same order",
            "Unable to complete payment using UPI",
            "Refund not received yet",
            "Transaction pending for long time",
            "My bank shows debit but order not confirmed"
        ],
        "Login Issue": [
            "Unable to login into my account",
            "Forgot password and reset link not working",
            "Account locked due to suspicious activity",
            "OTP not coming on my phone",
            "Email verification link expired",
            "Can't sign in using Google login"
        ],
        "Delivery Issue": [
            "My order is delayed",
            "Delivery boy didn't arrive",
            "Package shows delivered but not received",
            "Wrong address updated automatically",
            "Order stuck in transit",
            "Courier service is not responding"
        ],
        "Product Issue": [
            "Received damaged product",
            "Wrong item delivered",
            "Product quality is very poor",
            "Missing accessories in the package",
            "Product not working after 1 day",
            "Warranty not activated"
        ],
        "Subscription Issue": [
            "Subscription auto renewed without permission",
            "Unable to cancel subscription",
            "Charged even after cancellation",
            "Plan upgrade not reflected",
            "Premium features not available",
            "Subscription payment failed"
        ],
        "Account Issue": [
            "My account is suspended",
            "Profile details not updating",
            "Unable to change phone number",
            "Account hacked",
            "Need to delete account permanently",
            "Can't update email ID"
        ]
    }

    priority_mapping = {
        "Payment Issue": ["High", "High", "Medium"],
        "Login Issue": ["High", "Medium", "Low"],
        "Delivery Issue": ["High", "Medium", "Medium"],
        "Product Issue": ["High", "Medium", "Low"],
        "Subscription Issue": ["Medium", "Medium", "Low"],
        "Account Issue": ["High", "Medium", "Low"]
    }

    customer_names = ["Aman", "Ravi", "Zohib", "Sameer", "Neha", "Priya", "Ayesha", "Faizan", "Rohan", "Sana"]

    rows = []

    for _ in range(n_samples):
        category = random.choice(list(categories.keys()))
        issue_text = random.choice(categories[category])

        priority = random.choice(priority_mapping[category])
        customer = random.choice(customer_names)

        ticket = f"{issue_text}. Customer: {customer}."

        rows.append({
            "ticket_text": ticket,
            "category": category,
            "priority": priority
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"✅ Dataset generated successfully at: {output_path}")
    print(df.head())


if __name__ == "__main__":
    generate_support_ticket_dataset()
