#!/bin/sh
# Writes the build number (commits so far) and the commit into the built Info.plist, so that the app can say which build
# it is. Runs in each build of the app. Without git, for example in a downloaded copy, the values of the project stay.
plist="$TARGET_BUILD_DIR/$INFOPLIST_PATH"
cd "$SRCROOT" || exit 0
count=$(git rev-list --count HEAD 2>/dev/null) || exit 0
commit=$(git rev-parse --short=7 HEAD 2>/dev/null) || exit 0
[ -z "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] || commit="$commit+"
/usr/libexec/PlistBuddy -c "Set :CFBundleVersion $count" -c "Set :InkTeXCommit $commit" "$plist" || echo "warning: the build was not stamped"
exit 0
