let installPrompt;
const installButton = document.querySelector("#pwa-install");
const installHelp = document.querySelector("#install-help");
const isKannada = window.FIELDWISE_LANG === "kn";

function showInstallHelp(message) {
  if (!installHelp) return;
  installHelp.textContent = message;
  installHelp.hidden = false;
}

if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/service-worker.js").catch(error => {
      console.error("Service worker registration failed:", error);
    });
  });
}

window.addEventListener("beforeinstallprompt", event => {
  event.preventDefault();
  installPrompt = event;
});

window.addEventListener("appinstalled", () => {
  installPrompt = null;
  showInstallHelp(isKannada ? "Fieldwise ಆ್ಯಪ್ ಅನ್ನು ಸ್ಥಾಪಿಸಲಾಗಿದೆ." : "Fieldwise has been installed.");
});

installButton?.addEventListener("click", async () => {
  if (installPrompt) {
    try {
      installPrompt.prompt();
      const choice = await installPrompt.userChoice;
      if (choice.outcome === "accepted") {
        showInstallHelp(isKannada ? "ಸ್ಥಾಪನೆ ಪೂರ್ಣಗೊಳಿಸಲು ನಿಮ್ಮ ಬ್ರೌಸರ್‌ನ ಸೂಚನೆಗಳನ್ನು ಅನುಸರಿಸಿ." : "Follow your browser’s prompts to finish installing.");
      }
    } catch (error) {
      console.error("App installation prompt failed:", error);
      showInstallHelp(isKannada ? "ಸ್ಥಾಪನೆ ಪ್ರಾರಂಭಿಸಲಾಗಲಿಲ್ಲ. ನಿಮ್ಮ ಬ್ರೌಸರ್ ಮೆನುವಿನಿಂದ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ." : "Could not start installation. Try again from your browser menu.");
    } finally {
      installPrompt = null;
    }
    return;
  }

  const isAppleMobile = /iPhone|iPad|iPod/i.test(navigator.userAgent)
    || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  const alreadyInstalled = window.matchMedia("(display-mode: standalone)").matches || navigator.standalone === true;
  if (alreadyInstalled) {
    showInstallHelp(isKannada ? "Fieldwise ಆ್ಯಪ್ ಈಗಾಗಲೇ ಸ್ಥಾಪಿಸಲಾಗಿದೆ." : "Fieldwise is already installed.");
  } else if (isAppleMobile) {
    showInstallHelp(isKannada ? "Safariನಲ್ಲಿ ಹಂಚಿಕೆ ಬಟನ್ ಒತ್ತಿ, ನಂತರ ಮುಖಪುಟಕ್ಕೆ ಸೇರಿಸಿ ಆಯ್ಕೆಮಾಡಿ." : "In Safari, tap Share, then Add to Home Screen.");
  } else {
    showInstallHelp(isKannada ? "Chrome ಅಥವಾ Edge ಮೆನು ತೆರೆಯಿರಿ ಮತ್ತು ಆ್ಯಪ್ ಸ್ಥಾಪಿಸಿ ಆಯ್ಕೆಮಾಡಿ." : "In Chrome or Edge, open the menu and choose Install app.");
  }
});
