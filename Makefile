# Makefile for camera recorder project

.PHONY: clean clean-recordings all compile

# Default recording directory (matches main.py default)
RECORDINGS_DIR = ./recordings

all:
	@echo "Available targets:"
	@echo "  clean-recordings : Remove all files in the recordings directory"
	@echo "  clean           : Same as clean-recordings"

clean-recordings:
	@echo "Cleaning recordings directory: $(RECORDINGS_DIR)"
	@rm -rf "$(RECORDINGS_DIR)"/*
	@echo "Recordings directory cleaned."

# Alias clean to clean-recordings
clean: clean-recordings

compile:
	@echo "Compiling all Python files..."
	@python3 -m compileall -q .
	@echo "Python files compiled."