"""Plugins (docs/adr/0005): code that varies per fact source, overlay template, renderer or
publisher. Each kind has a typed Protocol (protocols.py); plugins are registered only in
config/plugins.yaml and loaded by registry.load_plugins(). Only modules in this package may be
named there, and the pipeline never imports a plugin module itself."""
