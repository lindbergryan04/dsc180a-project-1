# Q2 proposal assignment: requirements

Source: <https://dsc-capstone.org/2026-27/assignments/projects/q2-proposal/>, read on 2026-11-29.

This file restates the course page's requirements in our own words. It is not a copy of the page. Where this file and the page disagree, the page is correct. The last section lists places where the page contradicts itself.

## Overview

| Item | Value |
| --- | --- |
| Parts | Written proposal, schedule, elevator pitch |
| Weight | 15% of the DSC 180A grade, 5% per part |
| Due | Friday, Dec 4 (last week of classes) |
| Where | Gradescope, for all three parts |

The page gives two reasons for the assignment. Proposal writing is a job skill: industry data scientists write proposals to justify projects, and academic funding depends on grant proposals that read much like project proposals. The proposal is also the plan for Q2. It is required even when the mentor has already picked the Q2 project.

## Groups

- The Q2 project is group work. Nobody works alone.
- The group that submits the proposal is the group that does the project.
- The mentor decides how groups form. The page tells students to ask the mentor.
- Groups sign up for and attend the TA check-in together: <https://dsc-capstone.org/2026-27/assignments/projects/q1-week-9-10-checkin>.

## Past projects the page links

Last year's projects are on the showcase site (<https://dsc-capstone.org/showcase-26>). A spreadsheet lists every past capstone project: <https://docs.google.com/spreadsheets/d/1HJkTHUDJbfIPrPuMJ_DmWCvivxv5YU8Z_E8YCZao-84/edit#gid=511346602>. The page picks out three:

| Project | Mentor | Website | Code |
| --- | --- | --- | --- |
| BlockBazaar: smart contracts for decentralized e-commerce | Sheffield Nolan (Franklin Templeton) | <https://wenyuanchen1326.github.io/BlockBazaar/> | <https://github.com/matin-g/Q2-DSC180B-A02> |
| FinDL: a deep learning library for finance | Zhiting Hu | <https://nathansng.github.io/fintech_library/> | <https://github.com/nathansng/fintech_library> |
| Fungal feature importance for predicting cancer patients' life expectancy | Rob Knight | <https://mzh4ng.github.io/DSC180B_Q2_Project/> | <https://github.com/mzh4ng/DSC180B_Q2_Project> |

Each project also has a poster and a report linked from the course page. The page says the specific Q2 deliverables will be explained in January.

## Part 1: Written proposal (mentor grades, 5%)

### What the proposal has to accomplish

1. State the problem twice: once for a reader who knows nothing about the domain, and once for a domain expert such as the mentor.
2. Show why the problem is worth solving and what a finished project would change.
3. Give a domain expert enough detail to judge whether the methods can reach the goals in the time available.
4. Name the primary output: a report or paper, a website, or an application. Choosing one does not remove the other: a website project still writes a paper, and a paper project still builds a website.

### Required sections

The page models the proposal on a paper's introduction (covered in the methodology lesson), moving from broad to narrow. Much of it can be reused in the Q2 report's introduction, and it may overlap with the Q1 report.

1. **Context for a general audience.** Why the problem matters and why it deserves 10 weeks. Methodology staff, family, and hiring managers should all be able to follow it.
2. **Problem statement for a domain expert.** Narrow and precise. The page encourages a mathematical formulation. It asks: has earlier work attacked this exact problem? If so, where did it fall short? If not, why is the problem still worth asking? Which gap in existing solutions does this project fill? This section is technical and should name specific methods.
3. **Primary output.** Report or paper, website, or application. A project that analyzes data says how it will present the analysis. A project that generates data says how it will analyze what it generates.

### Feasibility

The proposal must also say what the project needs in order to succeed. If it uses data that the Q1 project did not use, the proposal has to show four things:

- the group can get the data;
- the data holds the information the project needs;
- there is enough data, and it is good enough;
- the group has the compute to process it.

The page's advice is to get the data while writing the proposal and run a preliminary analysis on it. It warns that groups in past years waited until Q2 to get their data, found it was unavailable or unhelpful, and lost much of the quarter.

### Working as a group

- The page treats the proposal as a contract for Q2. Group decisions hold even when not everyone agrees.
- Agree on a general theme. Full agreement on details is not required, since the specifics will change during the project.
- Split the work by strengths. Semi-independent pieces are fine. The page's example has one student build an ML model, a second run a statistical study of the model's output, and a third build custom visualizations.
- Each group submits a contributions statement with the Q2 project, as in Q1. The page says some students last year contributed a single-digit percentage of their group's work and their scores dropped. Assigning work in the proposal is meant to prevent that.

### Choosing the project

- Methodology assignments include brainstorming exercises for Q2 ideas.
- How much freedom a group has depends on the mentor, who may already have set the project.
- Discuss the proposal with the mentor regularly. Nothing in the final submission should surprise them.

### Submission

- One PDF per group on Gradescope.
- Must use the course LaTeX template on Overleaf: <https://www.overleaf.com/read/swwcqhtsdwbg#80379d>.
- The mentor grades it with the syllabus's general rubric: <https://dsc-capstone.org/2026-27/syllabus#general-rubric>.

## Part 2: Schedule (mentor grades, 5%)

### Contents

- A week-by-week plan covering 6 to 7 weeks.
- A grid with group members on one axis and weeks on the other. Each cell holds that person's deliverable for that week.
- A broad division of responsibilities among members.

The page suggests using the domain's Q1 pace as a guide: what the group did each week, and how much it finished.

### Rules for planning

- The schedule can change once work starts. Its purpose is accountability: everyone knows who owes what and when, so teammates can step in when someone is stuck.
- The amount of work scales with group size. A group of 4 should plan more than a group of 2. The page says the schedule will show whether a plan is too ambitious or too thin.
- DSC 180B is a 4-unit course, about 12 hours a week on average. Plan 11 of those hours for the project.
- Methodology lessons cover how to allocate weekly tasks.

### FAQ from the page

**Why plan 6 to 7 weeks of a 10-week quarter?** Three reasons: setbacks will happen; finished work still needs time to be polished for a broad audience; and a group that finishes early can add new questions.

**How specific should tasks be?** As specific as possible. A teammate or the mentor should know exactly what someone is doing from the task description alone. The page's test: a task that appears in more than one week is too vague. "EDA" by itself does not pass.

**How should tasks be divided?** By members' strengths, and so that tasks can run in parallel. Not so separated that members cannot follow or help each other.

### Submission

- One PDF per group on Gradescope, separate from the written proposal PDF.
- No required format. The page suggests a Google Doc table with one row per week and one column per member, exported to PDF.
- The mentor grades it with the general rubric. The page links this one to the 2025-26 syllabus: <https://dsc-capstone.org/2025-26/syllabus#general-rubric>.

## Part 3: Elevator pitch (TA grades, 5%)

### Format

- A spoken summary of the written proposal and why it matters, aimed at people outside the domain. The page's scenario: a job interviewer in April asks about your capstone.
- Length: 1 to 3 minutes in the description, 2 to 3 minutes in the rubric. Aim for 2 to 3.
- Spoken only, with no visuals. Keep implementation details to a minimum and spend the time on the problem, context, and motivation.
- Each student gives their own pitch. This is the one part not done as a group.

### Suggested structure

The page links a Northwestern guide on short scientific talks (<https://www.northwestern.edu/climb/pdfs-powerpoints/resources-oral/Intro%20to%20sci%20presentations%202010.pdf>) and lays out four parts:

1. **Context:** the background, and why the area is interesting.
2. **Complication:** what solutions exist now and where they fall short.
3. **Question:** the question that addresses the problem.
4. **Hypothesis:** the proposed solution, as a clear and quantifiable hypothesis.

A methodology lesson covers the same framework. The page recommends rewatching Prof. Benjamin Smarr's video: <https://youtu.be/5O1MVncfbf4>.

### Examples from last year's cohort

- <https://www.youtube.com/watch?v=OcSWT5ze1i8>
- <https://www.youtube.com/watch?v=lJg6p_GFtU4>

### Preparation tips from the page

- Build 4 to 5 slides to organize the pitch, even though none are shown. One idea per slide (for example, one per part of the structure above). Each slide title is a statement of the idea, with one drawing or explanation below it.
- Practice by talking through each slide as if to a listener, and phrase it differently each time. Your reliance on the slides should drop. Do not write a script and memorize it.
- Pitch to your group and let them interrupt with questions. If you can keep it going as a conversation, the pitch is strong.
- Stand, speak slowly, and enunciate.

### Submission

1. **Dry run.** Give an unpolished version to the TA and your group at the TA check-in. Sign-up is announced on Piazza.
2. **Final video.** Record yourself giving the pitch, upload it to YouTube, and submit the link on Gradescope. The video shows only you talking, with no slides. Concerns about this requirement go to the instructor.

Every group member records a separate video, even if the group wrote the pitches together and they are close to identical.

### Rubric

Six criteria, 1 point each:

| Area | Criterion |
| --- | --- |
| Style | 2 to 3 minutes long, clear, not rushed, not too basic |
| Style | Not overly scripted; looking at notes a little is fine |
| Setup | Introduces the problem area to a general audience |
| Setup | Explains to a general audience why the area is interesting |
| Approach | Describes the specific problem |
| Approach | Describes how the problem will be tackled and how success will be measured |

The page also gives a letter-grade table: A = 4, B = 3, C = 2, F = 0 points. It does not say how the 6 rubric points convert to a letter.

## Summary of deliverables

All three go to Gradescope by Friday, Dec 4.

| Deliverable | Submitted by | Format | Graded by |
| --- | --- | --- | --- |
| Written proposal | Group | PDF from the course LaTeX template | Mentor |
| Schedule | Group | PDF, any format | Mentor |
| Elevator pitch | Each student | Dry run at the TA check-in, then a YouTube link | TA |

## Inconsistencies on the course page (as of 2026-11-29)

- **TA check-in week.** The Groups and pitch sections say Week 8/9. The summary says Week 9/10. All three links go to `q1-week-9-10-checkin`.
- **Pitch length.** The description says 1 to 3 minutes. The rubric awards a point only for 2 to 3 minutes.
- **Schedule length.** The schedule is described as 6 to 7 weeks, but the responsibilities bullet says a 6-week schedule.
- **Rubric links.** The written proposal links the 2026-27 syllabus rubric. The schedule links the 2025-26 one.
- **Showcase link.** The link text reads `showcase-24`, but the URL goes to `showcase-26`.
