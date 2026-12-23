// Sends a chosen model file over HTTP instead of the websocket.
// Author: Hui Zhang <buaa.zhanghui@gmail.com>. Date: 2026-12-23.
// Copyright (c) 2026 Hui Zhang. All rights reserved.
(function () {
  "use strict";
  document.addEventListener(
    "change",
    async function (event) {
      const input = event.target;
      const marked = input && input.closest && input.closest(".vm-upload");
      if (!marked || input.type !== "file" || !input.files.length) {
        return;
      }
      const state = window.trame.state;
      const file = input.files[0];
      const form = new FormData();
      form.append("file", file);
      state.set("error", "");
      state.set("message", "Uploading " + file.name + "...");
      try {
        const address = "files/model?token=" + encodeURIComponent(state.get("transfer_token"));
        const answer = await fetch(address, { method: "POST", body: form });
        if (!answer.ok) {
          state.set("error", (await answer.text()) || "The upload failed");
          state.set("message", "Upload failed");
        }
      } catch (problem) {
        state.set("error", "The upload failed: " + problem.message);
        state.set("message", "Upload failed");
      } finally {
        input.value = ""; // so that the same file can be chosen again
      }
    },
    true,
  );
})();
