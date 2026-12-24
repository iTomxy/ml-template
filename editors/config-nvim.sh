#!/bin/sh

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit
src="$script_dir/_config--nvim"
dst="${XDG_CONFIG_HOME:-$HOME/.config}/nvim"

mkdir -p "$dst" && cp -R "$src"/. "$dst"/
