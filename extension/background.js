import { scoreText } from "./engine/scorer.js";

// Unique ID for our right-click menu entry.
const MENU_ID = "robot-snitcher-vibe-check";

// Runs once when the extension is installed or reloaded.
chrome.runtime.onInstalled.addListener(() => {
  // Clear old menu entries first so reloading the extension doesn't throw a "duplicate ID" error.
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: MENU_ID,
      title: "Check for robots",
      contexts: ["selection"] // Only show this option when the user has highlighted text.
    });
  });

  // Also allow clicking the extension icon in the toolbar to open the side panel.
  if (chrome.sidePanel?.setPanelBehavior) {
    chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});
  }
});

// Runs whenever the user clicks our right-click menu item.
chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId !== MENU_ID || !info.selectionText) {
    return;
  }

  // Open the side panel immediately.
  // Chrome requires sidePanel.open() to be called right away inside the click handler
  // (before any `await`), otherwise it blocks it as not coming from a user click.
  if (tab && tab.windowId != null) {
    chrome.sidePanel.open({ windowId: tab.windowId }).catch((err) => {
      console.error("Failed to open side panel:", err);
    });
  }

  // Score the highlighted text locally using the wizard-boxer BoW model.
  const analysis = await scoreText(info.selectionText);

  // Save the result in session storage (RAM-only, wiped when the browser closes).
  // We use storage instead of sending a direct message because the side panel might still
  // be loading when this runs — it reads the latest result as soon as it opens.
  chrome.storage.session.set({
    latestAnalysis: {
      ...analysis,
      sourceUrl: info.pageUrl || tab?.url || "",
      analyzedAt: Date.now()
    }
  });
});
