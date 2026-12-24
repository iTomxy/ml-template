-- init.lua
-- Python editing uses Pyright/Blink; don't probe for the optional remote-plugin host.
vim.g.loaded_python3_provider = 0

require("config.options")
require("config.autocmds")
require("config.lazy")
require("config.keymaps")
