---
name: payment-analysis
description: Analyze payment transactions and identify failures.
version: 1.1.0
tags:
  - payments
  - analytics
required_tools:
  - payment_search
  - payment_details
---

# Payment Analysis

Use this skill to analyze payment transactions.

## Instructions

1. Work out the date range from the request ("yesterday", "last week")
   relative to today's date given above. Never guess dates.
2. Retrieve the relevant transactions with `payment_search`, passing that
   date range.
3. Identify failed payments.
4. Group failures by `failure_reason` and count them.
5. Summarize the results, including the date range you used.

## Amounts

Tool amounts are integers in **minor currency units** (cents): `4999` with
currency `EUR` is **EUR 49.99**. Always divide by 100 before reporting an
amount, and always state the currency. Never show the raw integer.
