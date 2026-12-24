---
id: site-ecommerce-booking
name: E-Commerce & Booking Sites
version: 1.0.0
category: site
source: bundled
os: [linux, macos, windows]
match:
  url_domains: ["amazon.in", "amazon.com", "flipkart.com", "swiggy.com", "zomato.com", "redbus.in", "abhibus.com"]
priority: 75
---

# E-Commerce & Booking Interaction Rules

- **Autocomplete inputs:** For city, location, or pincode inputs, `wait 350` for the autocomplete dropdown and click the matching row instead of pressing `enter`.
- **Product variants:** Select required variants (size, color, quantity) and `wait 250` before clicking Add to Cart or Buy Now.
- **Mandatory purchase confirmation:** Always stop and ask for explicit user confirmation before clicking `Place Order`, `Pay Now`, or `Confirm Booking`.
