# Browser-MCP Orchestrator

Ask a question about public web pages and get a short report with quotes you can check.

Think of the app as a research assistant who bookmarks useful passages as they read. You share links and a question. The app compares the pages and points out what it couldn't find.

Imagine you're buying a gift. Paste links to two stores' return policies and ask something like this.

> Which store gives me more time to return a gift? Quote each deadline and tell me when the clock starts.

Both stores might give you 30 days, but one might count from the day you pay and the other from delivery.

## [Try the live demo](https://browser-mcp-orchestrator.onrender.com/)

Choose **Global interview planner** or **Support routing**, then select **Execute workflow**. Both examples use shared Groq quota. The free server can take about a minute to wake up. It handles one run at a time.

For custom research, use your own Groq key and one to four direct public HTTPS links. The hosted reader skips scripts and rejects redirects, query strings and pages over 2 MB. It can read HTML when sandboxed Chromium is unavailable. Run locally for the standard Playwright MCP workflow.

Export reports before leaving. Each browser session has a separate history of up to 25 runs. History expires after about an hour of inactivity and clears when the server sleeps or restarts. Benchmarks use offline simulations.

This branch uses the Dockerfile and hosted.py on Render Free. Store GROQ_API_KEY in Render's environment settings. Deployment is manual from the render-free branch. The setup instructions below describe local use.

## See it in action

These screenshots show real runs with made-up scenarios. You can explore both examples here without installing anything.

### Can everyone meet during working hours?

A candidate in London needs to interview with teams in Bengaluru and New York. There's no shared hour when everyone is working between 9 am and 5 pm.

The **Global interview planner** suggests two shorter conversations instead. It shows the times in each city and drafts an invitation. You can check everyone's calendars before sending it yourself.

![Two interview schedules with local times in London, Bengaluru and New York, plus a draft invitation](assets/interview-planner.png)

### How far can a $60 monthly budget go?

A support team expects 100,000 questions a month. It wants to set aside $6 for surprises. Can it afford to use a larger AI model for technical questions?

The app compared five options using rates published by Groq, an AI service. Here are two that fit the team's $54 spending limit.

- **$53.30 a month** for the larger model on technical questions and the smaller one on everything else.
- **$44.80 a month** for the smaller model alone.

Would customers get better answers for the extra $8.50 a month? The team would need to test that separately. These figures are estimates, and prices can change.

![Five monthly cost estimates and the published prices used to calculate them](assets/support-routing.png)

## Try it yourself

The app runs on your computer. If you're new here, start with the [Windows setup guide](DEVELOPER_GUIDE.md#windows-setup).

1. [Open the app](http://127.0.0.1:8000/). Choose an example or enter your question and public links in **Objective**.
2. Select **Analyze task** to preview the plan for free. This step doesn't visit the pages or contact an AI service.
3. When you're ready, [set up live research](DEVELOPER_GUIDE.md#run-a-live-task) and select **Execute workflow**. Both examples use Groq.
4. Read **Results** and follow the links under **Sources** to check the quotes in context.

**Leave out private information.** The app saves history on your computer. When you run a task, it may send your question and parts of the pages to an AI service. That service may charge you.

## What if the answer is incomplete?

Check which parts of your question are still open and why the app stopped. If a store's page says nothing about gifts, that doesn't mean the store refuses gift returns. Try adding a link to its gift policy and asking again.

Even a matching quote can miss an important exception. Check the original page before making a decision.

[Developer guide](DEVELOPER_GUIDE.md) · [How we test the app](benchmarks/README.md) · [Test results](benchmarks/SUMMARY.md)
