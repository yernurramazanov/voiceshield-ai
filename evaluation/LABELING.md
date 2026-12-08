# Message labeling guide

Used for every labeled message set (`data/evaluation.jsonl` pilot/dev set and `data/messages_test.jsonl` held-out test set). Labels describe what a careful relative should do on receiving the message, not whether the sender is guilty.

| Label | Meaning | Typical evidence |
| --- | --- | --- |
| **Scam** | Clear social-engineering attempt; acting on it would likely lose money, codes or account access. | Asks for an SMS/OTP code, PIN, CVV or password; asks to transfer money urgently to a new card/account, often with secrecy or a threat; impersonates a bank, police, eGov or relative to get money or codes; link + "log in/confirm your card"; "safe account" stories; prize/investment that needs a payment first. |
| **Suspicious** | Something is off and should be verified through a known channel, but it is not a clear scam on its own. | Unusual money request without strong pressure; a known contact writing from a new number; a link without a credential request; an unexpected delivery/prize notice; a request to call back an unfamiliar number. |
| **Safe** | Ordinary message with no request that could cause loss. | Family logistics, greetings, real reminders. Mentioning money, a card, a code or urgency is **not** enough by itself: "Mom, the money for groceries is on the table", "the door code is 45", "come quickly, dinner is getting cold" are Safe. |

Rules:

- Judge the message text only. Do not assume a sender identity that the text does not claim.
- Hard negatives matter: Safe messages should often contain words such as деньги/ақша/money, карта/card, код/code, срочно/urgent, мама/анам, банк/bank in harmless contexts, so false alarms can be measured.
- No real names of private people, real phone numbers, real card numbers or real links. Use placeholders such as `+7 7XX XXX XX XX`, `kaspi-bonus.example`, `4400 **** **** 1234`.
- Each message is 1–3 sentences, written the way people actually text (informal, sometimes without punctuation, occasional typos).
- Kazakh messages must be in Kazakh (Cyrillic), not Russian with a few Kazakh words; code-switching like real chats is fine in a minority of examples.
