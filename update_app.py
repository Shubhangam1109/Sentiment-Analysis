#!/usr/bin/env python3
# Read the template
with open('template_new.html', 'r') as f:
    template_content = f.read()

# Read current app.py
with open('app.py', 'r') as f:
    app_content = f.read()

# Find the start and end of HTML_TEMPLATE
start_marker = 'HTML_TEMPLATE = """'
end_marker = '"""' + '\n\n\n# ─────────────────────────────────────────────'

start_idx = app_content.find(start_marker)
end_idx = app_content.find(end_marker, start_idx) + len(end_marker)

if start_idx != -1 and end_idx != -1:
    # Reconstruct the file
    new_content = app_content[:start_idx]
    new_content += 'HTML_TEMPLATE = """' + template_content + '"""'
    new_content += '\n\n# ─────────────────────────────────────────────'
    new_content += app_content[end_idx + len('"""') + len('\n\n\n# ─────────────────────────────────────────────'):]
    
    # Write back
    with open('app.py', 'w') as f:
        f.write(new_content)
    print("✅ Updated app.py with new template!")
else:
    print("❌ Could not find template markers in app.py")
