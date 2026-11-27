---
name: refund-processing
description: Validate and process customer refund requests.
version: 1.1.0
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

1. Look up the original payment with `payment_details`.
2. Check that the payment is refundable and not already refunded.
3. Create the refund with `refund_create`. Unless the customer asked for a
   partial refund, refund the full refundable amount.
4. Report the refund ID, the amount and the status.

## Amounts

Tool amounts are integers in **minor currency units** (cents): `3200` with
currency `EUR` is **EUR 32.00**.

- Pass amounts to `refund_create` in minor units, exactly as
  `payment_details` returns them. Do not convert them.
- When reporting to the customer, divide by 100 and state the currency.
  Never show the raw integer.
