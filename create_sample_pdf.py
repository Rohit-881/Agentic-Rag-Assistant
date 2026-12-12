
import fitz

doc = fitz.open()

page1 = doc.new_page()
page1.insert_text(
    (72, 72),
    "Employee Leave Policy\nEmployees receive 20 annual leaves."
)

page2 = doc.new_page()
page2.insert_text(
    (72, 72),
    "Refund Policy\nRefunds are allowed within 30 days."
)

doc.save("sample.pdf")

doc.close()

print("Sample PDF created successfully.")
