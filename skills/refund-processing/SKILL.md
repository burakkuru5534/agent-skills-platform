---
name: refund-processing
description: Validate and process customer refund requests.
version: 1.0.0
tags:
  - payments
  - refunds
  - customer-support
required_tools:
  - payment_details
  - refund_create
---

# Refund Processing

Use this skill to handle a customer's refund request.

## Instructions

1. Look up the original payment.
2. Check that the payment is refundable and not already refunded.
3. Create the refund for the requested amount.
4. Report the refund ID and status.
