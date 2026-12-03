priority accuracy: 54 of 60 (run with -s to see this when the test passes)
disagreements:
  em-04260 gold=urgent yours=normal subject='David Marshall'
  em-05304 gold=normal yours=urgent subject='New E-mail address'
  em-06661 gold=normal yours=urgent subject='New Albany Sale'
  em-07767 gold=ignore yours=normal subject='Mexico Energy: Fundamentals Update - CERA Conferen'
  em-08472 gold=urgent yours=normal subject='Index Positions'
  em-21318 gold=normal yours=urgent subject='RE: Basin Analytics move - schedule'

code changes:
- date includes day-of-week
- ACTION and DUE are new response fields (to force model to determine if recepient is asked to do smtg)

# the label and reason for one email
uv run python -m cs329z_hw1.show priority em-05304

digest length: 0 of 5 days pass
2001-06-22: 393 words; the limit is 300 (len(digest.split()))
2001-07-05: 340 words; the limit is 300 (len(digest.split()))
2001-07-25: 417 words; the limit is 300 (len(digest.split()))
2001-08-08: 423 words; the limit is 300 (len(digest.split()))
2001-08-21: 420 words; the limit is 300 (len(digest.split()))