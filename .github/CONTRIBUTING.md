Contributions are welcome! 

## Website contact policy

Public email addresses are defined once in `_config.yml` under `email_addresses`.
Use `{% include contact-email.html %}` for a page's configured role, or pass
`role='general'`, `role='professional'`, or `role='opensource'` explicitly.
Author records use `email_role` instead of storing another copy of the address.
Software collection pages inherit `contact_email_role: opensource`; future
standalone product pages should use the same front matter and include in their
existing contact link. CV exports read the professional role from configuration.

For software, email is for correspondence. Bug reports belong in the project's
GitHub Issues, community questions in Discussions, and security disclosures in
GitHub Private Vulnerability Reporting. Keep these channels separate. Do not add
donation links or promotional funding widgets.

Bug reports and feature requests to the template  should be [submitted via GitHub](https://github.com/academicpages/academicpages.github.io/issues/new/choose). For questions concerning how to style the template, please feel free to start a [new discussion on GitHub](https://github.com/academicpages/academicpages.github.io/discussions). To preform a pull request:

1. Clone the repository.
1. Create a branch off of master and give it a meaningful name (e.g. `my-new-feature`).
1. Open a pull request on GitHub and describe the feature or fix.

Please remember that this repository is intended to remain an easy to use, generic, and ready-to-fork template that demonstrates the features of Academic Pages, so extremely narrowly foucsed features are likley to be rejected. Futhermore, some mild LLM / Agentic AI checks are in place to ensure that contrubtions are submitted by humans. 
