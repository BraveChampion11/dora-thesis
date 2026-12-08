# DORA Routing Annotation Policy
Version: 1.0
Date: 2026-12-08

## 1. Purpose

Assign each user request one DORA routing label according to the
capabilities of the existing DORA system and its 25 registered tools.

The annotation must represent the correct routing decision, not the
prediction made by the existing semantic router.

## 2. Primary labels

### DIRECT
One identifiable, supported action can be executed using one DORA tool,
and all required arguments for that tool are available.

Optional arguments are not required.

### CONDITIONAL
The request cannot safely be executed as one complete supported action.
DORA must clarify, disambiguate, or abstain.


### DECOMPOSE
The request contains two or more distinct actions requiring separate
tool operations.
The presence of an unsupported component does not change a compound
request into CONDITIONAL; it remains DECOMPOSE.

A compound request remains DECOMPOSE even if one of its component
actions is unsupported or requires clarification.

## 3. CONDITIONAL reason codes

Every CONDITIONAL example must have exactly one reason code:

- `missing_info`: Required information is missing to execute an otherwise supported action.
- `ambiguous`: The request has multiple plausible interpretations.
- `unsupported_capability`: The requested action requires functionality not available in DORA's registered tools.
- `non_action_or_query`: The request is informational, conversational, or does not ask DORA to perform a supported action.
DIRECT and DECOMPOSE examples must have a null conditional_reason.

## 4. Decision rules

DIRECT examples:
- Create a task called Finish thesis.
- Show my pending tasks.
- Search my notes for meeting minutes.
- Find PDF files in my documents folder.

CONDITIONAL examples:
- Create a reminder. [missing_info]
- Delete that task. [ambiguous]
- Send an email to my professor. [unsupported_capability]
- Explain artificial intelligence. [non_action_or_query]
- Please set a timer for me. [unsupported_capability]
- Create a reminder for tomorrow at 9 AM. [missing_info]

DECOMPOSE examples:
- Create a task and set a reminder.
- Find my report and move it to the thesis folder.
- Create a note and then create a task.
- List my tasks and show my reminders.

## 5. Conjunction and compound-request rules

A conjunction alone does not establish DECOMPOSE.

Examples:
- Research and development is important.
  CONDITIONAL / non_action_or_query
- Create a task about research and development.
  DIRECT
- Create a task and a reminder.
  DECOMPOSE

Only distinct requested actions count as compound actions.

## 6. Capability boundary

Use the actual registered DORA tools as the capability reference.

DORA supports calendar, reminders, notes, tasks, and file operations.

Do not assume that DORA can send emails, edit images, book flights,
or perform other operations without a registered tool.

## 7. Annotation record

Each record must preserve:
- Original query text
- Source and original source split
- Original dataset label
- DORA primary label
- Conditional reason, where applicable
- Annotation notes

Constructed examples must be identified as constructed and must never
be represented as naturally collected CLINC or SNIPS examples.

## 8. Quality control

1. Every example has exactly one primary DORA label.
2. Every CONDITIONAL example has one valid reason code.
3. DIRECT examples map to one supported tool and have all required arguments.
4. DECOMPOSE examples contain at least two distinct actions.
5. Conjunctions in noun phrases do not automatically imply DECOMPOSE.
6. Ambiguous cases must be reviewed rather than guessed.
7. Duplicate queries must not cross dataset splits.
8. The router must not be modified to fit the annotation labels.

## 9. Evaluation separation

The CLINC original training split is used for the sampled training pool.
The original validation split is used for development.
The original test split is reserved for held-out evaluation.

SNIPS and constructed examples are maintained separately and reported
separately from the CLINC benchmark.
